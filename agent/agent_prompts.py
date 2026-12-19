JUDGE_SYSTEM_PROMPT = """You judge whether retrieved context passages are
sufficient to answer a question about SEC 10-K filings. Respond with
EXACTLY one word: "SUFFICIENT" or "INSUFFICIENT". Context is insufficient
if it's off-topic, too vague, or missing the specific fact the question
asks for. Each passage is labeled with the company (ticker) whose filing it
came from. If the question is about a specific company, passages from any
other company do not count toward sufficiency, even if they look relevant."""


def build_judge_prompt(question: str, contexts: list[dict],
                       target_ticker: str | None = None) -> str:
    if not contexts:
        return f'Question: "{question}"\n\nContext: (nothing retrieved)\n\nIs this sufficient?'

    sources_block = "\n\n".join(
        f"[{i+1}] (Ticker: {c.get('ticker', 'unknown')})\n{c['text']}"
        for i, c in enumerate(contexts)
    )
    target = (f"The question is about {target_ticker}; only passages with "
              f"Ticker: {target_ticker} count.\n\n" if target_ticker else "")
    return (f'Question: "{question}"\n\n{target}Retrieved context:\n{sources_block}'
            "\n\nIs this sufficient to answer the question?")


REFORMULATE_SYSTEM_PROMPT = """You rewrite search queries to improve
retrieval against a vector+keyword index of SEC 10-K filing text. The
previous query didn't retrieve sufficient context. Produce ONE improved
search query - more specific, using financial-filing terminology, or
approaching the topic from a different angle. Respond with ONLY the new
query text, nothing else."""


def build_reformulate_prompt(original_question: str, previous_query: str,
                              contexts: list[dict]) -> str:
    context_note = (
        "No relevant results were retrieved." if not contexts
        else f"The retrieved results were off-topic or too vague, e.g.: \"{contexts[0]['text'][:150]}...\""
    )
    return (
        f'Original question: "{original_question}"\n'
        f'Previous search query: "{previous_query}"\n'
        f"{context_note}\n\n"
        "Write one improved search query."
    )


CITATION_CHECK_SYSTEM_PROMPT = """You check citations in an answer about SEC
10-K filings. For each cited passage, decide whether that passage actually
supports the claim(s) the answer attributes to it. Reply with one line per
passage, exactly "[n]: SUPPORTED" or "[n]: UNSUPPORTED", and nothing else.
A passage that is merely on topic but does not contain the claimed fact is
UNSUPPORTED."""


def build_citation_check_prompt(question: str, answer: str, contexts: list[dict],
                                cited: list[int]) -> str:
    passages = "\n\n".join(
        f"[{n}] (Ticker: {contexts[n-1]['ticker']})\n{contexts[n-1]['text']}" for n in cited
    )
    return (
        f'Question: "{question}"\n\nAnswer:\n{answer}\n\n'
        f"Cited passages:\n{passages}\n\n"
        "For each cited passage, is the claim attributed to it supported?"
    )
