from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
from sentence_transformers import SentenceTransformer

from .config import (
    ARTIFACT_DIR,
    CONFIG_PATH,
    DATA_PATH,
    DOCUMENTS_PATH,
    EMBEDDING_MODEL,
    INDEX_PATH,
)


@dataclass(slots=True)
class IngestResult:
    document_count: int
    dimension: int
    index_path: Path
    documents_path: Path
    config_path: Path


def load_documents(data_path: Path = DATA_PATH) -> list[dict[str, Any]]:
    with data_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, list):
        raise ValueError("data.json must contain a list of FAQ documents")

    documents: list[dict[str, Any]] = []
    for position, item in enumerate(payload):
        if not isinstance(item, dict):
            continue

        document_id = str(item.get("id") or f"doc_{position:04d}")
        text = str(item.get("text") or "").strip()
        metadata = item.get("metadata") or {}
        if not text:
            continue

        if not isinstance(metadata, dict):
            metadata = {"raw_metadata": metadata}

        question = str(metadata.get("question") or "").strip()
        combined_text = "\n\n".join(part for part in [question, text] if part)

        documents.append(
            {
                "id": document_id,
                "text": text,
                "metadata": metadata,
                "question": question,
                "combined_text": combined_text,
                "source_index": position,
            }
        )

    return documents


def build_index(
    data_path: Path = DATA_PATH,
    index_path: Path = INDEX_PATH,
    documents_path: Path = DOCUMENTS_PATH,
    config_path: Path = CONFIG_PATH,
    model_name: str = EMBEDDING_MODEL,
) -> IngestResult:
    documents = load_documents(data_path)
    if not documents:
        raise ValueError("No usable documents were found in data.json")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        [document["combined_text"] for document in documents],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    dimension = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, str(index_path))

    serialisable_documents = []
    for faiss_id, document in enumerate(documents):
        serialisable_documents.append(
            {
                "faiss_id": faiss_id,
                "id": document["id"],
                "text": document["text"],
                "metadata": document["metadata"],
                "question": document["question"],
                "combined_text": document["combined_text"],
                "source_index": document["source_index"],
            }
        )

    with documents_path.open("w", encoding="utf-8") as file:
        json.dump(serialisable_documents, file, ensure_ascii=False, indent=2)

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "embedding_model": model_name,
                "dimension": dimension,
                "document_count": len(documents),
                "index_type": "IndexFlatIP",
                "normalized_embeddings": True,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    return IngestResult(
        document_count=len(documents),
        dimension=dimension,
        index_path=index_path,
        documents_path=documents_path,
        config_path=config_path,
    )


if __name__ == "__main__":
    result = build_index()
    print(
        f"Built FAISS index for {result.document_count} documents at {result.index_path}"
    )
