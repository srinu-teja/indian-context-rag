"""
Task 1: Multilingual Query Understanding & Cross-Lingual Query Expansion
Supports Hindi (Devanagari), Roman Hindi (Hinglish), and English queries.
"""

from .schemas import QueryScript, QueryAnalysis
from .query_processor import MultilingualQueryProcessor, process_query

__all__ = [
    "QueryScript",
    "QueryAnalysis",
    "MultilingualQueryProcessor",
    "process_query",
]
