"""
Agentic RAG loop built on LangGraph: retrieve -> judge -> (reformulate ->
retrieve)* -> generate -> verify citations.

This wraps the naive chain from rag/chain.py with one extra piece of
reasoning: after retrieving, an LLM call judges whether the context is
actually sufficient to answer the question. If not, it rewrites the
search query and retries - up to MAX_RETRIES times - before falling back
to generating with whatever it has.

This is what makes the system "agentic" rather than plain RAG: it makes a
decision about its own retrieval quality instead of blindly trusting the
first search.

Usage:
    export OPENAI_API_KEY=sk-...
    python graph.py --question "What was the discussion of segment revenue?"
"""

import argparse
import os
import sys
from pathlib import Path
from typing import TypedDict

from langgraph.graph import StateGraph, END
from langsmith import traceable
from openai import OpenAI
from opentelemetry import trace
from sentence_transformers import SentenceTransformer
import weaviate

from companies import detect_ticker
from telemetry import capture_content, record_llm_call, setup_tracing
from weaviate_conn import connect

# reuse the naive chain's retrieval + generation building blocks
sys.path.insert(0, str(Path(__file__).parent.parent / "rag"))
from chain import retrieve_context, generate_answer, COLLECTION_NAME, EMBED_MODEL  # noqa: E402
from agent_prompts import (  # noqa: E402
    JUDGE_SYSTEM_PROMPT, build_judge_prompt,
    REFORMULATE_SYSTEM_PROMPT, build_reformulate_prompt,
    CITATION_CHECK_SYSTEM_PROMPT, build_citation_check_prompt,
)
from citations import extract_citations, parse_support_verdicts, split_by_existence  # noqa: E402

MAX_RETRIES = 2
UNVERIFIED_CONTEXT_NOTE = (
    "Note: after {n} search attempts the retrieved passages were not judged "
    "sufficient to answer this question, so treat this answer as unverified."
)
# gpt-6.1-terra rejects a custom temperature, so none of the calls below set one
JUDGE_MODEL = "gpt-6.1-terra"

tracer = trace.get_tracer(__name__)


class AgentState(TypedDict):
    original_question: str
    current_query: str
    target_ticker: str | None  # company the question names, if exactly one
    contexts: list[dict]
    is_sufficient: bool
    retries: int
    answer: str
    citation_check: dict  # {status, cited, nonexistent, unsupported}
    trace: list[str]  # human-readable log of what the agent decided, for demoing


def make_graph(weaviate_client, openai_client: OpenAI, embed_model: SentenceTransformer):
    collection = weaviate_client.collections.get(COLLECTION_NAME)

    @traceable(name="retrieve", run_type="retriever")
    def retrieve_node(state: AgentState) -> AgentState:
        contexts = retrieve_context(
            collection, embed_model, state["current_query"], ticker=state["target_ticker"]
        )
        # defence in depth: never keep a chunk from a company the question didn't ask about
        if state["target_ticker"]:
            contexts = [c for c in contexts if c["ticker"] == state["target_ticker"]]
        trace = state["trace"] + [f"Retrieved {len(contexts)} chunks for query: \"{state['current_query']}\""]
        return {**state, "contexts": contexts, "trace": trace}

    @traceable(name="judge_sufficiency", run_type="chain")
    def judge_node(state: AgentState) -> AgentState:
        with tracer.start_as_current_span("judge_sufficiency") as span:
            prompt = build_judge_prompt(
                state["original_question"], state["contexts"], state["target_ticker"]
            )
            response = openai_client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            verdict = response.choices[0].message.content.strip().upper()
            is_sufficient = verdict.startswith("SUFFICIENT")
            record_llm_call(span, JUDGE_MODEL, response)
            span.set_attribute("agent.judge.sufficient", is_sufficient)
            span.set_attribute("agent.attempt", state["retries"] + 1)
        trace = state["trace"] + [f"Judge verdict: {verdict}"]
        return {**state, "is_sufficient": is_sufficient, "trace": trace}

    @traceable(name="reformulate_query", run_type="chain")
    def reformulate_node(state: AgentState) -> AgentState:
        with tracer.start_as_current_span("reformulate_query") as span:
            prompt = build_reformulate_prompt(
                state["original_question"], state["current_query"], state["contexts"]
            )
            response = openai_client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[
                    {"role": "system", "content": REFORMULATE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            new_query = response.choices[0].message.content.strip()
            record_llm_call(span, JUDGE_MODEL, response)
            span.set_attribute("agent.attempt", state["retries"] + 1)
            capture_content(span, "retrieval.query", new_query)
        trace = state["trace"] + [f"Reformulated query: \"{new_query}\""]
        return {**state, "current_query": new_query, "retries": state["retries"] + 1, "trace": trace}

    @traceable(name="generate_answer", run_type="chain")
    def generate_node(state: AgentState) -> AgentState:
        answer = generate_answer(openai_client, state["original_question"], state["contexts"])
        trace = state["trace"] + ["Generated final answer."]
        return {**state, "answer": answer, "trace": trace}

    @traceable(name="verify_citations", run_type="chain")
    def verify_node(state: AgentState) -> AgentState:
        """Check every [n] in the answer exists, then that the passage supports the claim."""
        answer, contexts = state["answer"], state["contexts"]
        cited = extract_citations(answer)
        valid, nonexistent = split_by_existence(cited, len(contexts))
        unsupported: list[int] = []
        with tracer.start_as_current_span("verify_citations") as span:
            if valid:
                prompt = build_citation_check_prompt(state["original_question"], answer, contexts, valid)
                response = openai_client.chat.completions.create(
                    model=JUDGE_MODEL,
                    messages=[
                        {"role": "system", "content": CITATION_CHECK_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                )
                record_llm_call(span, JUDGE_MODEL, response)
                verdicts = parse_support_verdicts(response.choices[0].message.content)
                # a citation the checker didn't vouch for counts as unsupported
                unsupported = [n for n in valid if not verdicts.get(n, False)]
            if not cited:
                status = "uncited"  # e.g. an honest "the context doesn't say"
            elif nonexistent or unsupported:
                status = "failed"
            else:
                status = "verified"
            span.set_attribute("agent.citations.status", status)
            span.set_attribute("agent.citations.count", len(cited))
        check = {"status": status, "cited": cited, "nonexistent": nonexistent,
                 "unsupported": unsupported}
        trace = state["trace"] + [f"Citation check: {status}"
                                  + (f" (nonexistent {nonexistent}, unsupported {unsupported})"
                                     if status == "failed" else "")]
        if status == "failed":
            bad = sorted(set(nonexistent) | set(unsupported))
            answer += ("\n\nCitation check warning: " + ", ".join(f"[{n}]" for n in bad)
                       + " could not be verified against the retrieved passages.")
        if not state["is_sufficient"] and contexts:
            answer += "\n\n" + UNVERIFIED_CONTEXT_NOTE.format(n=state["retries"] + 1)
            trace = trace + ["Context was never judged sufficient; flagged the answer as unverified."]
        return {**state, "answer": answer, "citation_check": check, "trace": trace}

    def route_after_judge(state: AgentState) -> str:
        if state["is_sufficient"]:
            return "generate"
        if state["retries"] >= MAX_RETRIES:
            return "generate"  # give up and answer with best-effort context
        return "reformulate"

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("judge", judge_node)
    graph.add_node("reformulate", reformulate_node)
    graph.add_node("generate", generate_node)
    graph.add_node("verify", verify_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "judge")
    graph.add_conditional_edges("judge", route_after_judge, {
        "generate": "generate",
        "reformulate": "reformulate",
    })
    graph.add_edge("reformulate", "retrieve")
    graph.add_edge("generate", "verify")
    graph.add_edge("verify", END)

    return graph.compile()


@traceable(name="agentic_rag_run", run_type="chain")
def run_agent(question: str, weaviate_host="localhost", weaviate_port=8080,
              weaviate_grpc_port=50051) -> dict:
    with tracer.start_as_current_span("agent.run") as span:
        capture_content(span, "agent.question", question)
        with tracer.start_as_current_span("load_embedding_model"):
            embed_model = SentenceTransformer(EMBED_MODEL)
        openai_client = OpenAI()
        with tracer.start_as_current_span("weaviate.connect"):
            weaviate_client = connect(weaviate_host, weaviate_port, weaviate_grpc_port)
        try:
            app = make_graph(weaviate_client, openai_client, embed_model)
            initial_state: AgentState = {
                "original_question": question,
                "current_query": question,
                "target_ticker": detect_ticker(question),
                "contexts": [],
                "is_sufficient": False,
                "retries": 0,
                "answer": "",
                "citation_check": {},
                "trace": [],
            }
            final_state = app.invoke(initial_state)
        finally:
            weaviate_client.close()

        span.set_attribute("agent.citations", final_state["citation_check"].get("status", "none"))
        span.set_attribute("agent.retries", final_state["retries"])
        span.set_attribute("agent.context_count", len(final_state["contexts"]))
        # "retries_exhausted" means the answer was generated from context the
        # judge rejected: the responses worth reviewing first.
        span.set_attribute(
            "agent.outcome",
            "sufficient" if final_state["is_sufficient"] else "retries_exhausted",
        )

    return final_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True)
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY before running this.")

    setup_tracing()
    result = run_agent(args.question)

    print(f"\nQuestion: {args.question}\n")
    print("Agent trace:")
    for step in result["trace"]:
        print(f"  - {step}")
    print(f"\nAnswer:\n{result['answer']}")


if __name__ == "__main__":
    main()
