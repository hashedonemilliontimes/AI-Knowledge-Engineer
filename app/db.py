"""Chroma vector store for document chunks.

Mapping of the planned table layout onto Chroma:
    doc_chunk_id     -> Chroma `id` (str) and metadata["doc_chunk_id"] (int, sortable)
    doc_chunk_tx     -> Chroma `document` (the text that gets embedded)
    doc_vector_mtda  -> Chroma `metadata` (flat: str / int / float / bool only)
    create_ts        -> metadata["create_ts"]  (ISO-8601 UTC, kept across re-runs)
    update_ts        -> metadata["update_ts"]  (changes only when the chunk text/metadata changes)
"""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from .config import settings

_TS_KEYS = ("create_ts", "update_ts")


def get_client() -> chromadb.ClientAPI:
    if settings.chroma_mode == "http":
        return chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    return chromadb.PersistentClient(path=settings.chroma_dir)


@lru_cache(maxsize=1)
def get_embedding_function() -> SentenceTransformerEmbeddingFunction:
    """Local open-source embedder (downloaded from Hugging Face on first use, then cached).

    Default: Alibaba-NLP/gte-modernbert-base - 768 dims, 8192-token context, so the
    largest table chunks (~860 tokens) are embedded without truncation.
    """
    return SentenceTransformerEmbeddingFunction(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        normalize_embeddings=True,
        # The checkpoint ships as float16, which is ~10x slower on CPU; float32 is fast.
        # (String, not torch.float32: Chroma stores these kwargs as JSON in the collection.)
        model_kwargs={"dtype": "float32"},
    )


def get_collection(client: chromadb.ClientAPI | None = None):
    client = client or get_client()
    return client.get_or_create_collection(
        name=settings.chroma_collection,
        embedding_function=get_embedding_function(),
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"description": "NAGA rules chunks (heading + table aware)"},
    )


def get_all_records() -> dict:
    """Return all stored Chroma fields, analogous to SELECT * from the collection."""
    result = get_collection().get(
        include=["documents", "metadatas", "embeddings"]
    )
    # Chroma returns embeddings as a NumPy array; convert it for JSON responses.
    if result["embeddings"] is not None:
        result["embeddings"] = result["embeddings"].tolist()
    return result


def get_chunk_by_id(chunk_id: str) -> dict | None:
    """Fetch one stored chunk's text and metadata by its Chroma ID."""
    normalized_id = str(chunk_id).strip()
    if not normalized_id:
        return None

    collection = get_client().get_collection(name=settings.chroma_collection)
    result = collection.get(
        ids=[normalized_id],
        include=["documents", "metadatas"],
    )
    ids = result.get("ids") or []
    if not ids:
        return None

    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    return {
        "id": ids[0],
        "text": documents[0] if documents else "",
        "metadata": metadatas[0] if metadatas else {},
    }


def get_bm25_corpus() -> list[dict]:
    """Fetch chunk text and metadata for lexical search; embeddings are unnecessary."""
    # Get the collection without attaching the embedding function: BM25 does not
    # use vectors, and this avoids initializing the local embedding model.
    collection = get_client().get_collection(name=settings.chroma_collection)
    result = collection.get(include=["documents", "metadatas"])
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or [{} for _ in documents]

    return [
        {"id": doc_id, "text": text, "metadata": metadata or {}}
        for doc_id, text, metadata in zip(result["ids"], documents, metadatas)
        if text
    ]


def get_submission_rule_chunks() -> list[dict]:
    """Fetch the GI and No-Gi submission-technique tables for targeted queries."""
    collection = get_client().get_collection(name=settings.chroma_collection)
    result = collection.get(
        where={"block_type": "table"},
        include=["documents", "metadatas"],
    )
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or [{} for _ in documents]
    matches = []

    for chunk_id, text, metadata in zip(result["ids"], documents, metadatas):
        metadata = metadata or {}
        section = str(metadata.get("section", "")).upper()
        text_upper = (text or "").upper()
        if (
            section in {"GI RULES", "NO GI RULES"}
            and "SUBMISSION TECHNIQUES" in text_upper
            and text
        ):
            matches.append({"id": chunk_id, "text": text, "metadata": metadata})

    # Keep No-Gi first by default, useful for queries that don't specify a ruleset.
    matches.sort(key=lambda chunk: 0 if chunk["metadata"].get("ruleset") == "no_gi" else 1)
    return matches


def upsert_records(records: list[dict], source: str) -> dict:
    """Sync chunk records for one source document into Chroma.

    Unchanged chunks (same content_hash at the same id) are skipped, so re-running
    /chunk doesn't re-embed the whole document. Chunks that no longer exist are deleted.
    """
    col = get_collection()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    existing = col.get(where={"source": source}, include=["metadatas"])
    old = dict(zip(existing["ids"], existing["metadatas"]))

    ids, docs, metas = [], [], []
    unchanged = 0
    for r in records:
        cid = str(r["doc_chunk_id"])
        meta = dict(r["doc_vector_mtda"])
        prev = old.get(cid)
        if prev and all(prev.get(k) == v for k, v in meta.items()):
            unchanged += 1
            continue
        meta["create_ts"] = prev.get("create_ts", now) if prev else now
        meta["update_ts"] = now
        ids.append(cid)
        docs.append(r["doc_chunk_tx"])
        metas.append(meta)

    if ids:
        col.upsert(ids=ids, documents=docs, metadatas=metas)

    new_ids = {str(r["doc_chunk_id"]) for r in records}
    stale = [i for i in old if i not in new_ids]
    if stale:
        col.delete(ids=stale)

    return {
        "collection": settings.chroma_collection,
        "upserted": len(ids),
        "unchanged": unchanged,
        "deleted": len(stale),
        "total_in_collection": col.count(),
    }
