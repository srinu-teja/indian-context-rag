"""Data schemas for Task 1: Multilingual Query Understanding."""

from dataclasses import dataclass, field
from enum import Enum
from typing import List


class QueryScript(str, Enum):
    DEVANAGARI = "devanagari"
    ROMAN_HINDI = "roman_hindi"
    ENGLISH = "english"
    MIXED = "mixed"


@dataclass
class QueryAnalysis:
    """Structured output of Task 1 query preprocessing and cross-lingual expansion."""

    raw_query: str
    normalized_query: str
    script: QueryScript
    target_language: str  # 'hi' or 'en'
    devanagari_query: str
    english_query: str
    expanded_queries: List[str] = field(default_factory=list)
    detected_entities: List[str] = field(default_factory=list)
    is_indian_context_query: bool = False
