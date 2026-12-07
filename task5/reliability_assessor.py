"""
Interpretable Reliability Assessment Engine
Task 5 Component (Meda Srinivas Teja's Core Module)
Computes High/Medium/Low rating with interpretable factor breakdown and natural-language justification.
"""

from typing import List, Tuple, Optional
from .schemas import (
    EvidencePassage,
    ReliabilityRating,
    ReliabilityFactorReport,
    SourceSignal,
)
from .agentic_llm import AgentSystem


class ReliabilityAssessor:
    """
    Evaluates evidence reliability along four interpretable dimensions:
    1. Source Quality & Independence
    2. Indian Context Alignment
    3. OCR Extraction Quality Calibration
    4. Cross-Source Agreement vs Unresolved Contradictions (Agentic)
    """

    def __init__(
        self,
        high_threshold: float = 0.75,
        medium_threshold: float = 0.50,
        min_sources_for_high: int = 2,
        agent_system: Optional[AgentSystem] = None,
    ):
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold
        self.min_sources_for_high = min_sources_for_high
        self.agent_system = agent_system or AgentSystem()

    def _score_sources(self, passages: List[EvidencePassage]) -> Tuple[float, str]:
        if not passages:
            return 0.0, "no sources available"

        signal_weights = {
            SourceSignal.HIGH: 1.0,
            SourceSignal.MEDIUM: 0.65,
            SourceSignal.LOW: 0.20,
            SourceSignal.UNKNOWN: 0.40,
        }

        weights = [signal_weights.get(p.parsed_source_signal(), 0.40) for p in passages]
        avg_score = sum(weights) / len(weights)

        # Check independence (distinct source types / domains)
        unique_types = {p.source_type for p in passages}
        has_multiple_independent = len(passages) >= self.min_sources_for_high and len(unique_types) >= 2

        if has_multiple_independent and avg_score >= 0.75:
            reason = "multiple independent high-credibility sources support the main points"
        elif has_multiple_independent:
            reason = "supported by multiple sources of varying authority"
        else:
            reason = "reliance on limited or single-source evidence"

        return avg_score, reason

    def _score_india_context(self, passages: List[EvidencePassage]) -> Tuple[float, str]:
        if not passages:
            return 0.0, "no Indian context evidence"

        scores = [p.india_rel for p in passages]
        avg_india = sum(scores) / len(scores)

        if avg_india >= 0.80:
            reason = "India-context evidence is strong and directly responsive"
        elif avg_india >= 0.55:
            reason = "moderate Indian-context relevance present across sources"
        else:
            reason = "weak or incidental Indian-context connection"

        return avg_india, reason

    def _score_ocr_quality(self, passages: List[EvidencePassage]) -> Tuple[float, str]:
        ocr_passages = [p for p in passages if p.is_ocr()]
        if not ocr_passages:
            return 1.0, "all evidence retrieved from direct digital text (no OCR artifacts)"

        confidences = [p.ocr_conf for p in ocr_passages if p.ocr_conf is not None]
        if not confidences:
            return 0.7, "OCR text present with unknown OCR confidence"

        avg_conf = sum(confidences) / len(confidences)
        min_conf = min(confidences)

        if min_conf >= 0.88:
            reason = "OCR-extracted text used in the answer has high confidence"
            score = avg_conf
        elif min_conf >= 0.70:
            reason = "OCR text has moderate confidence; minor textual imperfections possible"
            score = avg_conf * 0.85
        else:
            reason = f"low OCR confidence ({min_conf:.2f}) detected in one or more scanned sources"
            score = avg_conf * 0.50

        return score, reason

    def _check_agreement_and_contradictions(
        self, passages: List[EvidencePassage]
    ) -> Tuple[float, bool, str, str]:
        """
        Agentic Cross-Source Corroboration.
        Delegates deep contradiction analysis to the Semantic Contradiction Agent.
        """
        if len(passages) < 2:
            return 0.6, False, "single source; unable to test cross-source corroboration", "N/A"

        # Agentic Evaluation
        has_contradiction, reasoning = self.agent_system.semantic_contradiction_agent(passages)

        if not has_contradiction:
            agreement_score = 0.90
            reason = "no major unresolved contradiction was found across sources"
        else:
            agreement_score = 0.50
            reason = "potential divergence or debate noted across different interpretations"

        return agreement_score, has_contradiction, reason, reasoning

    def assess_reliability(
        self, passages: List[EvidencePassage]
    ) -> Tuple[ReliabilityRating, str, ReliabilityFactorReport]:
        """
        Produces a transparent, interpretable reliability assessment.
        Matches the illustrative format:
        Reliability: HIGH / MEDIUM / LOW
        Why: multiple independent sources support the main points; India-context evidence is strong;
             OCR-extracted text used in the answer has high confidence; no major unresolved contradiction was found.
        """
        if not passages:
            factors = ReliabilityFactorReport(
                source_authority_score=0.0,
                india_context_score=0.0,
                ocr_quality_score=0.0,
                cross_source_agreement_score=0.0,
                unresolved_contradictions_detected=False,
                diagnostic_reasons=["No evidence provided to evaluate."],
                semantic_analysis_reasoning="No passages analyzed."
            )
            return ReliabilityRating.LOW, "no supporting evidence was retrieved", factors

        src_score, src_reason = self._score_sources(passages)
        india_score, india_reason = self._score_india_context(passages)
        ocr_score, ocr_reason = self._score_ocr_quality(passages)
        agree_score, has_contradiction, agree_reason, agent_reasoning = self._check_agreement_and_contradictions(passages)

        # Composite score calculation
        # Weights: Source credibility (35%), India context (25%), Agreement (20%), OCR quality (20%)
        composite = (
            0.35 * src_score
            + 0.25 * india_score
            + 0.20 * agree_score
            + 0.20 * ocr_score
        )

        # Penalty rules:
        # 1. If relying solely on Low credibility sources, cap at MEDIUM or LOW
        all_low_source = all(p.parsed_source_signal() == SourceSignal.LOW for p in passages)
        if all_low_source:
            composite = min(composite, 0.45)

        # 2. If severe unresolved contradiction, cap below HIGH
        if has_contradiction:
            composite = min(composite, 0.70)

        # Assign discrete label
        if composite >= self.high_threshold:
            rating = ReliabilityRating.HIGH
        elif composite >= self.medium_threshold:
            rating = ReliabilityRating.MEDIUM
        else:
            rating = ReliabilityRating.LOW

        # Compile natural language explanation
        explanation_parts = [
            src_reason,
            india_reason,
            ocr_reason,
            agree_reason,
        ]
        explanation = "; ".join(explanation_parts) + "."

        factors = ReliabilityFactorReport(
            source_authority_score=round(src_score, 3),
            india_context_score=round(india_score, 3),
            ocr_quality_score=round(ocr_score, 3),
            cross_source_agreement_score=round(agree_score, 3),
            unresolved_contradictions_detected=has_contradiction,
            diagnostic_reasons=explanation_parts,
            semantic_analysis_reasoning=agent_reasoning
        )

        return rating, explanation, factors
