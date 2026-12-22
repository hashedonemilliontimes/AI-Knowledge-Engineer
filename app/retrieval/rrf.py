"""Reciprocal Rank Fusion for combining BM25 and vector retrieval."""

from __future__ import annotations

import argparse
import json
import re

from ..db import get_submission_rule_chunks
from .bm25 import search_bm25
from .vectormatching import search_vectors

_SUBMISSION_TERM_RE = re.compile(
    r"\b(?:"
    r"toe\s*holds?|heel\s*hooks?|foot\s*locks?|ankle\s*locks?|knee\s*bars?|"
    r"arm\s*bars?|wrist\s*locks?|leg\s*locks?|chokes?|guillotines?|"
    r"gogoplatas?|omoplatas?|twisters?|scissors\s*takedowns?|"
    r"calf\s*(?:crunches|compressions|slicers)|bicep\s*(?:crunches|compressions|slicers)|"
    r"submission(?:s|\s+techniques?)?"
    r")\b",
    re.IGNORECASE,
)


def _is_submission_query(query: str) -> bool:
    return bool(_SUBMISSION_TERM_RE.search(query))


def _prioritize_submission_tables(query: str, results: list[dict], top_k: int) -> list[dict]:
    """Promote canonical Gi/No-Gi legality tables for submission technique questions."""
    if not _is_submission_query(query):
        return results[:top_k]

    tables = get_submission_rule_chunks()
    query_lower = query.casefold()
    if re.search(r"\bno[\s-]?gi\b", query_lower):
        tables.sort(key=lambda item: 0 if item["metadata"].get("ruleset") == "no_gi" else 1)
    elif re.search(r"\bgi\b", query_lower):
        tables.sort(key=lambda item: 0 if item["metadata"].get("ruleset") == "gi" else 1)

    merged = {str(item["id"]): item for item in results}
    # Give these canonical tables a clear fusion margin so they cannot be pushed
    # below unrelated top-5 results by a generic lexical/vector match.
    for rank, table in enumerate(tables, start=1):
        chunk_id = str(table["id"])
        current = merged.get(chunk_id, {})
        current.update(table)
        current["rrf_score"] = max(float(current.get("rrf_score", 0.0)), 1.0 - rank * 0.001)
        current.setdefault("sources", {})["submission_rule_table"] = {
            "rank": rank,
            "reason": "submission-technique query",
        }
        merged[chunk_id] = current

    return sorted(merged.values(), key=lambda item: item["rrf_score"], reverse=True)[:top_k]


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[dict]:
    """Merge ranked result lists using 1 / (rrf_k + rank)."""
    fused: dict[str, dict] = {}

    for source_index, ranked_list in enumerate(ranked_lists):
        source_name = "bm25" if source_index == 0 else "vector"
        for rank, result in enumerate(ranked_list, start=1):
            chunk_id = str(result["id"])
            entry = fused.setdefault(
                chunk_id,
                {
                    "id": chunk_id,
                    "text": result["text"],
                    "metadata": result.get("metadata") or {},
                    "rrf_score": 0.0,
                    "sources": {},
                },
            )
            contribution = 1.0 / (rrf_k + rank)
            entry["rrf_score"] += contribution
            entry["sources"][source_name] = {
                "rank": rank,
                "score": result.get("score"),
                "rrf_contribution": contribution,
            }

    merged = sorted(fused.values(), key=lambda item: item["rrf_score"], reverse=True)
    return merged[:top_k]


def hybrid_search(
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    where: dict | None = None,
) -> list[dict]:
    """Retrieve with BM25 and vector search, then merge both result lists by RRF."""
    query = query.strip()
    if not query or top_k <= 0:
        return []

    candidate_k = max(candidate_k, top_k)
    bm25_results = search_bm25(query, top_k=candidate_k)
    vector_results = search_vectors(query, top_k=candidate_k, where=where)
    fused = reciprocal_rank_fusion(
        [bm25_results, vector_results],
        top_k=max(candidate_k, top_k),
        rrf_k=rrf_k,
    )
    return _prioritize_submission_tables(query, fused, top_k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run hybrid BM25 + vector search with RRF.")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args()

    print(json.dumps(hybrid_search(args.query, args.top_k, args.candidate_k, args.rrf_k), indent=2))
