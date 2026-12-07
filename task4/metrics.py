"""
Task 4 IR Evaluation Metrics: Precision@K, Recall@K, DCG@K, and nDCG@K.
"""

import math
from typing import Dict, List, Sequence


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: set, k: int) -> float:
    """Computes Precision@K over the top-K retrieved items."""
    if k <= 0:
        return 0.0
    top_k = list(ranked_ids)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / k


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: set, k: int) -> float:
    """Computes Recall@K over the top-K retrieved items."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = list(ranked_ids)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Computes Discounted Cumulative Gain (DCG@K) using exponential gain (2^rel - 1)."""
    total = 0.0
    for idx, rel in enumerate(list(relevances)[:k], start=1):
        total += ((2.0 ** rel) - 1.0) / math.log2(idx + 1)
    return total


def ndcg_at_k(ranked_ids: Sequence[str], graded_relevance: Dict[str, float], k: int) -> float:
    """Computes Normalized Discounted Cumulative Gain (nDCG@K)."""
    if k <= 0 or not graded_relevance:
        return 0.0
    ranked_rels = [graded_relevance.get(doc_id, 0.0) for doc_id in list(ranked_ids)[:k]]
    ideal_rels = sorted(graded_relevance.values(), reverse=True)[:k]
    idcg = dcg_at_k(ideal_rels, k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(ranked_rels, k) / idcg


def evaluate_ranking_batch(
    results: List[Dict], k: int = 3
) -> Dict[str, float]:
    """
    Computes macro-averaged Precision@K, Recall@K, and nDCG@K across benchmark queries.
    Each item in `results` has keys: 'ranked_ids', 'graded_relevance', 'relevant_threshold'.
    """
    if not results:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "ndcg_at_k": 0.0}

    p_scores, r_scores, n_scores = [], [], []
    for item in results:
        ranked = item["ranked_ids"]
        graded = item["graded_relevance"]
        thresh = item.get("relevant_threshold", 2.0)
        rel_set = {doc_id for doc_id, grade in graded.items() if grade >= thresh}
        p_scores.append(precision_at_k(ranked, rel_set, k))
        r_scores.append(recall_at_k(ranked, rel_set, k))
        n_scores.append(ndcg_at_k(ranked, graded, k))

    n = len(results)
    return {
        f"precision@{k}": round(sum(p_scores) / n, 4),
        f"recall@{k}": round(sum(r_scores) / n, 4),
        f"ndcg@{k}": round(sum(n_scores) / n, 4),
    }
