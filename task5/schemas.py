"""
Data Schemas and Contracts for Task 5
Multi-Document Summarization, Reliability Assessment & End-to-End Integration
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any


class SourceSignal(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"
    UNKNOWN = "Unknown"

    @classmethod
    def from_str(cls, val: str) -> "SourceSignal":
        val_lower = str(val).strip().lower()
        if "high" in val_lower:
            return cls.HIGH
        elif "med" in val_lower:
            return cls.MEDIUM
        elif "low" in val_lower:
            return cls.LOW
        return cls.UNKNOWN


class ReliabilityRating(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass
class EvidencePassage:
    """
    Represents an evidence passage produced by Tasks 1-4.
    Matches the schema established in project documentation (Page 6).
    """
    id: str  # e.g., 'S1', 'S2'
    text: str
    source_type: str  # e.g., 'English academic source', 'Indian scholarly Hindi source'
    query_rel: float  # [0.0 - 1.0] Query relevance from Task 4
    india_rel: float  # [0.0 - 1.0] Indian context relevance from Task 4
    source_signal: str  # 'High', 'Medium', 'Low' source credibility tier
    ocr_conf: Optional[float] = None  # None for direct web text, [0.0 - 1.0] for OCR text
    language: str = "hi"  # 'hi', 'en', 'sa', etc.
    url_or_provenance: Optional[str] = None
    title: Optional[str] = None

    def parsed_source_signal(self) -> SourceSignal:
        return SourceSignal.from_str(self.source_signal)

    def is_ocr(self) -> bool:
        return self.ocr_conf is not None


@dataclass
class ReliabilityFactorReport:
    """Interpretable factor scores underlying the reliability assessment."""
    source_authority_score: float  # [0.0 - 1.0]
    india_context_score: float  # [0.0 - 1.0]
    ocr_quality_score: float  # [0.0 - 1.0] (1.0 if no OCR or high OCR)
    cross_source_agreement_score: float  # [0.0 - 1.0]
    unresolved_contradictions_detected: bool
    diagnostic_reasons: List[str] = field(default_factory=list)
    semantic_analysis_reasoning: str = ""


@dataclass
class SummaryResult:
    """Final output of Task 5 pipeline."""
    query: str
    answer: str
    target_language: str
    cited_sources: List[str]  # e.g., ['S1', 'S2', 'S3']
    reliability: ReliabilityRating  # HIGH, MEDIUM, LOW
    reliability_explanation: str  # Natural language 'Why: ...' explanation
    factors: ReliabilityFactorReport
    used_passages: List[EvidencePassage] = field(default_factory=list)
    agentic_logs: List[str] = field(default_factory=list)

    def to_formatted_display(self) -> str:
        """Renders the output formatted according to Page 7 of the project specification."""
        sources_str = ", ".join(self.cited_sources) if self.cited_sources else "None"
        output_lines = [
            f"उत्तर ({self.target_language.upper()}):",
            f"{self.answer}",
            "",
            f"Reliability: {self.reliability.value}",
            f"Why: {self.reliability_explanation}",
            f"Sources used: {sources_str}"
        ]
        return "\n".join(output_lines)
