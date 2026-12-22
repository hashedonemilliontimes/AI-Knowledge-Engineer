"""Semantic vector retrieval over the chunk embeddings stored in Chroma."""

from __future__ import annotations

import argparse
import json

from ..db import get_collection


def search_vectors(
    query: str,
    top_k: int = 5,
    where: dict | None = None,
) -> list[dict]:
    """Embed a query and return the nearest Chroma chunk documents."""
    query = query.strip()
    if not query:
        return []
    if top_k <= 0:
        return []

    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []

    result = collection.query(
        query_texts=[query],
        n_results=min(top_k, count),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    ids = result.get("ids") or [[]]
    documents = result.get("documents") or [[]]
    metadatas = result.get("metadatas") or [[]]
    distances = result.get("distances") or [[]]

    matches = []
    for doc_id, text, metadata, distance in zip(
        ids[0], documents[0], metadatas[0], distances[0]
    ):
        matches.append(
            {
                "id": doc_id,
                "distance": float(distance),
                # Cosine distance is 1 - similarity, so this is a useful 0-1 score.
                "score": float(1 - distance),
                "text": text,
                "metadata": metadata or {},
            }
        )
    return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search Chroma chunks by vector similarity.")
    parser.add_argument("query", help="Semantic search query")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    print(json.dumps(search_vectors(args.query, top_k=args.top_k), indent=2))
