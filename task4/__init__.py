"""
Task 4: Indian-Context Evidence Ranking Pipeline & IR Evaluation (Precision@K / nDCG)
Uses multilingual sentence embeddings, Indic textual cues, and decoupled source signals.
"""

from .embedder import MultilingualEmbedder
from .ranker import IndianContextRanker, rank_evidence
from .metrics import precision_at_k, recall_at_k, dcg_at_k, ndcg_at_k, evaluate_ranking_batch

__all__ = [
    "MultilingualEmbedder",
    "IndianContextRanker",
    "rank_evidence",
    "precision_at_k",
    "recall_at_k",
    "dcg_at_k",
    "ndcg_at_k",
    "evaluate_ranking_batch",
]
