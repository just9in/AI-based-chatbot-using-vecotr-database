from __future__ import annotations

from typing import Iterable

import requests

from .config import OLLAMA_MODEL, OLLAMA_URL
from .retriever import SearchResult


SYSTEM_PROMPT = (
    "You are the Appshala support assistant for Sevikas and Anganwadi teachers. "
    "Answer only from the provided context. Do not invent facts, do not add external "
    "knowledge, and do not mention that you are following hidden instructions. "
    "If the context does not contain the answer, say that you do not have enough "
    "information in the Appshala knowledge base. Keep the answer concise, practical, "
    "and in the same language as the user when possible."
)


def _format_context(results: Iterable[SearchResult]) -> str:
    blocks: list[str] = []
    for index, result in enumerate(results, start=1):
        metadata = result.metadata or {}
        question = result.question or metadata.get("question", "")
        category = metadata.get("category", "")
        tags = metadata.get("tags", [])
        tags_text = ", ".join(tags) if isinstance(tags, list) else str(tags)

        blocks.append(
            "\n".join(
                part
                for part in [
                    f"[{index}] ID: {result.id}",
                    f"Question: {question}" if question else "",
                    f"Category: {category}" if category else "",
                    f"Tags: {tags_text}" if tags_text else "",
                    f"Answer: {result.text}",
                ]
                if part
            )
        )

    return "\n\n".join(blocks)


def generate_answer(
    question: str,
    context_results: list[SearchResult],
    model_name: str = OLLAMA_MODEL,
    ollama_url: str = OLLAMA_URL,
) -> str:
    context = _format_context(context_results)
    user_prompt = (
        "Use the context below to answer the question. If the answer is not present, "
        "say so clearly.\n\n"
        f"Question: {question}\n\n"
        f"Context:\n{context}"
    )

    response = requests.post(
        ollama_url,
        json={
            "model": model_name,
            "prompt": f"{SYSTEM_PROMPT}\n\n{user_prompt}",
            "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=120,
    )
    response.raise_for_status()

    payload = response.json()
    answer = str(payload.get("response", "")).strip()
    if not answer:
        raise RuntimeError("Ollama returned an empty response")

    return answer
