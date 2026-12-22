"""RAG answer generation using hybrid retrieval and Claude."""

from __future__ import annotations

import re

from anthropic import Anthropic

from .config import settings
from .retrieval.rrf import hybrid_search


_SOURCE_RE = re.compile(
    r"(?i)(?:['\"]?Sources['\"]?|Sources)\s*[:=]\s*\[([^\]\n]*)\]"
)


def extract_source_ids(answer: str, valid_ids: set[str] | None = None) -> list[str]:
    """Extract chunk IDs from Sources: [..], optionally rejecting hallucinated IDs."""
    cited: list[str] = []
    for match in _SOURCE_RE.findall(answer):
        for chunk_id in re.findall(r"\d+", match):
            if valid_ids is not None and chunk_id not in valid_ids:
                continue
            if chunk_id not in cited:
                cited.append(chunk_id)
    return cited


def format_context(chunks: list[dict]) -> str:
    """Add an explicit chunk ID label to every retrieved context chunk."""
    if not chunks:
        return "No relevant rulebook context was retrieved."

    blocks = []
    for chunk in chunks:
        chunk_id = str(chunk["id"])
        metadata = chunk.get("metadata") or {}
        section = metadata.get("section_path") or metadata.get("section") or "NAGA Rules"
        blocks.append(
            f"[Chunk ID: {chunk_id}]\n"
            f"Section: {section}\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(blocks)


def answer_question(question: str, top_k: int = 5) -> dict:
    """Retrieve top hybrid chunks, ask Claude to answer, and return source IDs."""
    if top_k <= 0:
        top_k = 5

    chunks = hybrid_search(question, top_k=top_k)
    context = format_context(chunks)

    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set (see .env)")

    client = Anthropic(api_key=settings.anthropic_api_key)
    response = client.messages.create(
        model=settings.claude_model,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": (
                    "You are a NAGA (North American Grappling Association) rulebook assistant. "
                    "Answer the user's question using ONLY the supplied context chunks. "
                    "Keep the answer concise and no more than 6 sentences. "
                    "Do not invent rules or cite a chunk that is not provided. "
                    "Do not use or cite chunks which are irrelevant to the question. "
                    "End your answer with the exact source marker format: "
                    "Sources: [ChunkId 1, ChunkId 2]. Use 'Sources: []' if no chunk supports the answer.\n\n"
                    f"Question: {question}\n\n"
                    f"Context chunks:\n{context}"
                ),
            }
        ],
    )

    answer = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )

    valid_ids = {str(chunk["id"]) for chunk in chunks}
    source_ids = extract_source_ids(answer, valid_ids=valid_ids)
    cited_chunks = [chunk for chunk in chunks if str(chunk["id"]) in source_ids]

    return {
        "answer": answer,
        "source_ids": source_ids,
        "cited_chunks": cited_chunks,
        "chunks": chunks,
        "model": settings.claude_model,
    }