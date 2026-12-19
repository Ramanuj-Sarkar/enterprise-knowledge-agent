"""
FastAPI service wrapping the agentic RAG pipeline (agent/graph.py).

Endpoints:
    GET  /health          - liveness check
    POST /ask              - ask a question, get an answer + sources + agent trace

Usage:
    export OPENAI_API_KEY=sk-...
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent / "agent"))
from graph import run_agent  # noqa: E402
from telemetry import setup_tracing  # noqa: E402

app = FastAPI(
    title="Enterprise Knowledge Agent",
    description="Agentic RAG over SEC 10-K filings, backed by Weaviate + LangGraph.",
    version="0.1.0",
)

if setup_tracing():
    # health checks would otherwise drown out real requests
    FastAPIInstrumentor.instrument_app(app, excluded_urls="health")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class Source(BaseModel):
    ticker: str
    doc_id: str
    chunk_id: str
    score: float | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    retries: int
    context_sufficient: bool | None = None  # False: retries ran out, answer is best-effort
    citation_status: str | None = None  # verified | failed | uncited
    trace: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        result = run_agent(
            request.question,
            # docker-compose sets these; the defaults suit a local run
            weaviate_host=os.environ.get("WEAVIATE_HOST", "localhost"),
            weaviate_port=int(os.environ.get("WEAVIATE_PORT", "8080")),
            weaviate_grpc_port=int(os.environ.get("WEAVIATE_GRPC_PORT", "50051")),
        )
    except Exception as e:
        # Don't leak internal stack traces to callers - log server-side
        # instead in a real deployment (this is where LangSmith tracing
        # + structured logging would hook in).
        raise HTTPException(status_code=502, detail=f"Agent execution failed: {type(e).__name__}") from e

    return AskResponse(
        question=request.question,
        answer=result["answer"],
        sources=[
            Source(ticker=c["ticker"], doc_id=c["doc_id"], chunk_id=c["chunk_id"], score=c.get("score"))
            for c in result["contexts"]
        ],
        retries=result["retries"],
        context_sufficient=result.get("is_sufficient"),
        citation_status=result.get("citation_check", {}).get("status"),
        trace=result["trace"],
    )
