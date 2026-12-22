"""BM25 lexical retrieval over the chunks stored in Chroma."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from ..db import get_bm25_corpus

_TOKEN_RE = re.compile(r"[\w]+(?:['’-][\w]+)*", re.UNICODE)


def tokenize(text: str) -> list[str]:
	"""Lowercase text and retain words, numbers, and joined terms such as no-gi."""
	return _TOKEN_RE.findall(text.casefold())


def search_bm25(query: str, top_k: int = 5) -> list[dict]:
	"""Rank Chroma chunks by BM25 and include their metadata in the results."""
	query_tokens = tokenize(query)
	if not query_tokens or top_k <= 0:
		return []

	corpus = get_bm25_corpus()
	if not corpus:
		return []

	tokenized_documents = [tokenize(record["text"]) for record in corpus]
	bm25 = BM25Okapi(tokenized_documents)
	scores = bm25.get_scores(query_tokens)
	query_terms = set(query_tokens)

	# Avoid returning unrelated chunks with a zero score when no query term matched.
	ranked = [
		(index, float(score))
		for index, score in enumerate(scores)
		if query_terms.intersection(tokenized_documents[index])
	]
	ranked.sort(key=lambda item: item[1], reverse=True)

	return [
		{
			"id": corpus[index]["id"],
			"score": score,
			"text": corpus[index]["text"],
			"metadata": corpus[index]["metadata"],
		}
		for index, score in ranked[:top_k]
	]
