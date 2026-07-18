"""Deterministic retrieval metrics over binary document-level relevance."""

import math


def recall_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = set(_unique(retrieved)[:k]) & relevant
    return len(hits) / len(relevant)


def mrr(relevant: set[str], retrieved: list[str]) -> float:
    for rank, doc_id in enumerate(_unique(retrieved), start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    ranking = _unique(retrieved)[:k]
    hits = enumerate(ranking, start=1)
    dcg = sum(_gain(position) for position, doc_id in hits if doc_id in relevant)
    ideal = sum(_gain(position) for position in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def _gain(position: int) -> float:
    return 1.0 / math.log2(position + 1)


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))
