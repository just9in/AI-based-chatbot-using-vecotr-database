from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
from sentence_transformers import SentenceTransformer

from .config import (
    CONFIG_PATH,
    DOCUMENTS_PATH,
    EMBEDDING_MODEL,
    INDEX_PATH,
)
from .ingest import build_index


@dataclass(slots=True)
class SearchResult:
    faiss_id: int
    id: str
    score: float
    text: str
    question: str
    metadata: dict[str, Any]
    combined_text: str


class Retriever:
    def __init__(
        self,
        index_path: Path = INDEX_PATH,
        documents_path: Path = DOCUMENTS_PATH,
        config_path: Path = CONFIG_PATH,
        model_name: str = EMBEDDING_MODEL,
    ) -> None:
        self.index_path = index_path
        self.documents_path = documents_path
        self.config_path = config_path
        self.model_name = model_name
        self.model: SentenceTransformer | None = None
        self.index = None
        self.documents: list[dict[str, Any]] = []

    def _get_model(self) -> SentenceTransformer:
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def ensure_ready(self) -> None:
        if not self.index_path.exists() or not self.documents_path.exists():
            build_index()

        self.index = faiss.read_index(str(self.index_path))
        with self.documents_path.open("r", encoding="utf-8") as file:
            self.documents = json.load(file)

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if self.index is None or not self.documents:
            self.ensure_ready()

        assert self.index is not None
        model = self._get_model()

        query_embedding = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        scores, indices = self.index.search(query_embedding, top_k)
        results: list[SearchResult] = []
        for score, faiss_id in zip(scores[0], indices[0], strict=False):
            if faiss_id < 0 or faiss_id >= len(self.documents):
                continue

            document = self.documents[faiss_id]
            results.append(
                SearchResult(
                    faiss_id=faiss_id,
                    id=str(document.get("id", "")),
                    score=float(score),
                    text=str(document.get("text", "")),
                    question=str(document.get("question", "")),
                    metadata=dict(document.get("metadata", {})),
                    combined_text=str(document.get("combined_text", "")),
                )
            )

        return results


_DEFAULT_RETRIEVER = Retriever()


def search(query: str, top_k: int = 3) -> list[SearchResult]:
    return _DEFAULT_RETRIEVER.search(query=query, top_k=top_k)
