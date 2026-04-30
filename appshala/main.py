from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import TOP_K_DEFAULT
from .ingest import build_index
from .llm import generate_answer
from .retriever import Retriever


app = FastAPI(
    title="Appshala Local RAG API",
    description="FastAPI backend for the Appshala offline FAQ assistant.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever = Retriever()


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=TOP_K_DEFAULT, ge=1, le=10)


class ChatSource(BaseModel):
    id: str
    score: float
    question: str
    text: str
    metadata: dict[str, Any]


class ChatResponse(BaseModel):
    answer: str
    query: str
    sources: list[ChatSource]


class IngestResponse(BaseModel):
    document_count: int
    dimension: int
    index_path: str
    documents_path: str
    config_path: str


@app.on_event("startup")
def warm_up_index() -> None:
    retriever.ensure_ready()


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "service": "Appshala Local RAG API"}


@app.post("/ingest", response_model=IngestResponse)
def ingest() -> IngestResponse:
    result = build_index()
    retriever.index = None
    retriever.documents = []
    retriever.ensure_ready()
    return IngestResponse(
        document_count=result.document_count,
        dimension=result.dimension,
        index_path=str(result.index_path),
        documents_path=str(result.documents_path),
        config_path=str(result.config_path),
    )


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    try:
        results = retriever.search(payload.query, top_k=payload.top_k)
    except Exception as exc:  # pragma: no cover - FastAPI error path
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if not results:
        raise HTTPException(status_code=404, detail="No matching Appshala content found")

    try:
        answer = generate_answer(payload.query, results)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to generate answer from Ollama: {exc}",
        ) from exc

    return ChatResponse(
        answer=answer,
        query=payload.query,
        sources=[
            ChatSource(
                id=result.id,
                score=result.score,
                question=result.question,
                text=result.text,
                metadata=result.metadata,
            )
            for result in results
        ],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("appshala.main:app", host="0.0.0.0", port=8000, reload=False)
