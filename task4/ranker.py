"""
Task 4: Indian-Context Evidence Ranking Pipeline
Prioritizes relevant primary and scholarly evidence using:
1. Multilingual sentence embeddings (cosine similarity across expanded queries)
2. Indic textual & institutional cues (Devanagari/Sanskrit terms, primary texts, Indian domains)
3. Source authority signals — explicitly DECOUPLED from contextual relevance so Task 5
   can inspect both relevance and reliability transparently.
"""

import re
from typing import List, Optional, Tuple
from task1.schemas import QueryAnalysis
from task2.schemas import SourceTier
from task3.schemas import PreparedPassage
from task5.schemas import EvidencePassage
from .embedder import MultilingualEmbedder


INDIC_PRIMARY_CUES = {
    "राम", "श्रीराम", "भगवान", "वाल्मीकि", "रामायण", "रामचरितमानस", "पुराण",
    "अध्यात्म", "श्लोक", "शिलालेख", "मंदिर", "संस्कृत", "शास्त्रीय", "भक्ति",
    "पूजा", "चरक", "सुश्रुत", "संहिता", "त्रिदोष", "आयुर्वेद", "नालंदा",
    "महाविहार", "विश्वविद्यालय", "सिंधु", "हड़प्पा", "सभ्यता", "लिपि", "भारतीय",
    "पुरातत्व", "सर्वेक्षण", "मर्यादा", "पुरुषोत्तम", "धर्म", "अवतार", "भारत",
    "ram", "rama", "valmiki", "ramayana", "purana", "sanskrit", "charaka",
    "sushruta", "tridosha", "ayurveda", "nalanda", "mahavihara", "harappan",
    "indus", "asi", "rbi", "npci", "upi", "ayush", "imps", "india", "indian",
    "bharat", "gupta", "devanagari",
}

INDIAN_AUTHORITATIVE_DOMAINS = (
    ".gov.in", ".nic.in", ".ac.in", "rbi.org.in", "npci.org.in", "sanskritdocuments.org"
)

SOURCE_TIER_TO_SIGNAL = {
    SourceTier.ACADEMIC: "High",
    SourceTier.INSTITUTIONAL: "High",
    SourceTier.SCHOLARLY: "High",
    SourceTier.PRIMARY_MANUSCRIPT: "High",
    SourceTier.INSCRIPTION_PHOTO: "Medium",
    SourceTier.NEWS: "Medium",
    SourceTier.UNKNOWN: "Medium",
    SourceTier.BLOG: "Low",
}

SIGNAL_NUMERIC = {"High": 1.0, "Medium": 0.65, "Low": 0.20}


class IndianContextRanker:
    """
    Ranks prepared passages from Task 3 and emits standardized Task 5 EvidencePassage objects.
    Crucially decouples:
      - query_rel (semantic + lexical query relevance)
      - india_rel (Indian-context alignment & Indic textual cues)
      - source_signal (independent provenance credibility: High / Medium / Low)
    """

    DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

    def __init__(self, embedder: Optional[MultilingualEmbedder] = None):
        self.embedder = embedder or MultilingualEmbedder()

    def compute_query_relevance(
        self, query_analysis: QueryAnalysis, passage: PreparedPassage
    ) -> float:
        """
        Computes query relevance in [0.0, 1.0] using max & mean multilingual cosine similarity
        across the normalized query and its cross-lingual expansions.
        """
        p_vec = self.embedder.embed(f"{passage.title} {passage.text}")
        sims = [
            self.embedder.cosine_similarity(self.embedder.embed(q), p_vec)
            for q in query_analysis.expanded_queries
        ]
        if not sims:
            return 0.0

        max_sim = max(sims)
        mean_sim = sum(sims) / len(sims)

        # Light lexical overlap reinforcement
        q_tokens = set()
        for q in query_analysis.expanded_queries:
            q_tokens.update(re.findall(r"[\w\u0900-\u097F]{2,}", q.lower()))
        p_tokens = set(re.findall(r"[\w\u0900-\u097F]{2,}", f"{passage.title} {passage.text}".lower()))
        lex_overlap = len(q_tokens & p_tokens) / max(1, min(len(q_tokens), 8))

        raw = 0.60 * max_sim + 0.20 * mean_sim + 0.20 * min(1.0, lex_overlap)
        # Calibrate into a realistic [0.0, 0.98] range
        calibrated = min(0.98, max(0.05, raw * 1.15))
        return round(calibrated, 3)

    def compute_india_context_relevance(self, passage: PreparedPassage) -> float:
        """
        Computes Indian-context alignment score in [0.0, 1.0] from:
        - Indic script presence (Devanagari / Sanskrit)
        - Primary Indic textual & institutional cues
        - Authoritative Indian provenance domains
        Note: Intentionally independent of source reliability (even an Indian blog can have high india_rel).
        """
        combined = f"{passage.title} {passage.text}".lower()
        score = 0.25

        # 1. Devanagari / Sanskrit script signal
        dev_chars = len(self.DEVANAGARI_RE.findall(combined))
        if dev_chars >= 15:
            score += 0.30
        elif dev_chars > 0:
            score += 0.15

        # 2. Primary Indic textual / cultural / institutional cues
        cue_hits = sum(1 for cue in INDIC_PRIMARY_CUES if cue in combined)
        score += min(0.35, cue_hits * 0.10)

        # 3. Indian domain / primary artifact bonus
        if any(dom in (passage.domain or "").lower() for dom in INDIAN_AUTHORITATIVE_DOMAINS):
            score += 0.15
        if passage.source_tier in (SourceTier.PRIMARY_MANUSCRIPT, SourceTier.INSCRIPTION_PHOTO):
            score += 0.10

        return round(min(0.99, max(0.10, score)), 3)

    def determine_source_signal(self, passage: PreparedPassage) -> str:
        """Maps provenance tier independently of contextual relevance."""
        return SOURCE_TIER_TO_SIGNAL.get(passage.source_tier, "Medium")

    def rank(
        self,
        query_analysis: QueryAnalysis,
        passages: List[PreparedPassage],
        top_k: Optional[int] = None,
    ) -> List[EvidencePassage]:
        """
        Scores every passage along decoupled axes and sorts by a balanced primary-evidence
        ranking objective (query relevance + Indian-context alignment + source authority + OCR clarity).
        """
        scored: List[Tuple[float, EvidencePassage]] = []

        for p in passages:
            q_rel = self.compute_query_relevance(query_analysis, p)
            ind_rel = self.compute_india_context_relevance(p)
            src_sig = self.determine_source_signal(p)
            src_num = SIGNAL_NUMERIC.get(src_sig, 0.5)
            ocr_factor = 1.0 if p.ocr_conf is None else p.ocr_conf

            # Ranking score prioritizes relevant primary/scholarly Indian-context evidence
            # while still keeping decoupled fields intact for Task 5 reliability analysis.
            if query_analysis.is_indian_context_query:
                rank_score = (
                    0.35 * q_rel + 0.25 * ind_rel + 0.30 * src_num + 0.10 * ocr_factor
                )
            else:
                rank_score = (
                    0.50 * q_rel + 0.10 * ind_rel + 0.30 * src_num + 0.10 * ocr_factor
                )

            evidence = EvidencePassage(
                id=p.passage_id,
                text=p.text,
                source_type=p.source_type,
                query_rel=q_rel,
                india_rel=ind_rel,
                source_signal=src_sig,
                ocr_conf=p.ocr_conf,
                language=p.language,
                url_or_provenance=p.url,
                title=p.title,
            )
            scored.append((rank_score, evidence))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        ranked = [ev for _, ev in scored]
        if top_k is not None:
            ranked = ranked[:top_k]
        return ranked


def rank_evidence(
    query_analysis: QueryAnalysis,
    passages: List[PreparedPassage],
    top_k: Optional[int] = None,
) -> List[EvidencePassage]:
    """Convenience entry point for Task 4."""
    return IndianContextRanker().rank(query_analysis, passages, top_k=top_k)
