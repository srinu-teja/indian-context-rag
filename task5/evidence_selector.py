"""
Evidence Selection and Diversity Filter
Task 5 Component (Akshay's Core Module)
Removes redundancy, prevents single-source dominance, and filters low-quality evidence.
"""

from typing import List, Set, Optional
import re
from .schemas import EvidencePassage, SourceSignal
from .agentic_llm import AgentSystem


class EvidenceSelector:
    """
    Selects diverse, non-redundant evidence passages while respecting
    source credibility and context relevance constraints.
    Now incorporates an Autonomous OCR Uncertainty Agent.
    """

    def __init__(
        self,
        max_passages: int = 5,
        max_per_source_type: int = 2,
        similarity_threshold: float = 0.65,
        min_query_rel: float = 0.40,
        ocr_confidence_threshold: float = 0.70,  # Raised to trigger agent more often
        agent_system: Optional[AgentSystem] = None,
    ):
        self.max_passages = max_passages
        self.max_per_source_type = max_per_source_type
        self.similarity_threshold = similarity_threshold
        self.min_query_rel = min_query_rel
        self.ocr_confidence_threshold = ocr_confidence_threshold
        self.agent_system = agent_system or AgentSystem()

    def _tokenize(self, text: str) -> Set[str]:
        """Simple multilingual tokenization for Jaccard similarity."""
        tokens = re.findall(r"[\w']+", text.lower())
        return set(tokens)

    def _jaccard_similarity(self, tokens_a: Set[str], tokens_b: Set[str]) -> float:
        if not tokens_a or not tokens_b:
            return 0.0
        intersection = len(tokens_a.intersection(tokens_b))
        union = len(tokens_a.union(tokens_b))
        return intersection / union if union > 0 else 0.0

    def compute_composite_priority(self, passage: EvidencePassage) -> float:
        """
        Computes composite ranking priority using Autonomous OCR Uncertainty Routing.
        """
        # Source Signal mapping
        sig_map = {
            SourceSignal.HIGH: 1.0,
            SourceSignal.MEDIUM: 0.65,
            SourceSignal.LOW: 0.20,
            SourceSignal.UNKNOWN: 0.40,
        }
        src_score = sig_map.get(passage.parsed_source_signal(), 0.40)

        # Agentic OCR evaluation
        ocr_score = 1.0
        if passage.is_ocr():
            conf = passage.ocr_conf if passage.ocr_conf is not None else 0.5
            if conf < self.ocr_confidence_threshold:
                # Dynamic Uncertainty Routing via Agent
                decision, adjustment = self.agent_system.ocr_evaluator_agent(passage)
                if decision == "DISCARD":
                    return -1.0  # Force rejection
                ocr_score = adjustment
            else:
                ocr_score = conf

        # Balanced formula
        score = (
            0.40 * passage.query_rel
            + 0.25 * passage.india_rel
            + 0.25 * src_score
            + 0.10 * ocr_score
        )
        return score

    def select_evidence(self, candidates: List[EvidencePassage]) -> List[EvidencePassage]:
        """
        Filters and selects the top non-redundant evidence items.
        """
        if not candidates:
            return []

        # 1. Filter out completely irrelevant passages
        filtered = [
            p for p in candidates if p.query_rel >= self.min_query_rel
        ]
        if not filtered:
            filtered = list(candidates)

        # 2. Sort by composite priority score (respecting OCR agent DISCARD rejections)
        scored_candidates = [
            (p, self.compute_composite_priority(p)) for p in filtered
        ]
        non_rejected = [(p, s) for p, s in scored_candidates if s >= 0.0]
        if non_rejected:
            scored_candidates = non_rejected
        scored_candidates.sort(key=lambda x: x[1], reverse=True)

        # If strong/moderate authority evidence exists, suppress low-credibility blogs/spam
        has_credible_pool = sum(
            1
            for p, _ in scored_candidates
            if p.parsed_source_signal() in (SourceSignal.HIGH, SourceSignal.MEDIUM)
        ) >= 2

        selected: List[EvidencePassage] = []
        source_counts: dict = {}
        seen_token_sets: List[Set[str]] = []

        for passage, score in scored_candidates:
            if len(selected) >= self.max_passages:
                break

            if has_credible_pool and passage.parsed_source_signal() == SourceSignal.LOW:
                continue

            # Check source type dominance limit
            current_count = source_counts.get(passage.source_type, 0)
            if current_count >= self.max_per_source_type:
                continue

            # Check redundancy against already selected passages
            tokens = self._tokenize(passage.text)
            is_redundant = False
            for seen_tokens in seen_token_sets:
                sim = self._jaccard_similarity(tokens, seen_tokens)
                if sim >= self.similarity_threshold:
                    is_redundant = True
                    break

            if is_redundant:
                continue

            # Accept passage
            selected.append(passage)
            source_counts[passage.source_type] = current_count + 1
            seen_token_sets.append(tokens)

        return selected
