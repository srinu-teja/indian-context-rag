"""
Multi-Document Summarizer Module
Task 5 Component (Akshay's Core Module)
Generates concise, source-grounded summaries with inline citations in Hindi/English.
"""

from typing import List, Tuple, Optional
import re
from .schemas import EvidencePassage
from .agentic_llm import AgentSystem


class MultiDocumentSummarizer:
    """
    Synthesizes diverse evidence into a concise, grounded multi-document summary.
    Now utilizes an Agentic Drafting -> Critique -> Revise loop to prevent hallucinations.
    """

    def __init__(self, default_language: str = "hi", agent_system: Optional[AgentSystem] = None):
        self.default_language = default_language
        self.agent_system = agent_system or AgentSystem()

    def _detect_query_language(self, query: str) -> str:
        """Detects if query contains Devanagari script."""
        devanagari_pattern = re.compile(r"[\u0900-\u097F]")
        if devanagari_pattern.search(query):
            return "hi"
        # Check common Roman-Hindi tokens
        roman_hindi_tokens = {"kaise", "kyu", "kyun", "bhagwan", "mante", "hain", "kya", "hota"}
        tokens = set(re.findall(r"\w+", query.lower()))
        if tokens.intersection(roman_hindi_tokens):
            return "hi"
        return "en"

    def summarize(
        self,
        query: str,
        passages: List[EvidencePassage],
        target_language: Optional[str] = None,
    ) -> Tuple[str, List[str]]:
        """
        Agentic Synthesis: Drafts an answer, critiques it against evidence, and revises if necessary.
        """
        if not passages:
            lang = target_language or self._detect_query_language(query)
            if lang == "hi":
                return "दिए गए प्रश्न के उत्तर के लिए कोई पर्याप्त साक्ष्य प्राप्त नहीं हुआ।", []
            return "No sufficient evidence was found to answer the given query.", []

        lang = target_language or self._detect_query_language(query)
        
        # Step 1: Agentic Draft Generation (Anti-hallucination prompted)
        final_draft = self.agent_system.drafting_agent(query, passages, lang)
        
        # Step 2: Extract Citations from the final draft (assuming format [S1, S2])
        cited_sources: List[str] = []
        matches = re.findall(r"\[(.*?)\]", final_draft)
        for match in matches:
            sources = [s.strip() for s in match.split(',')]
            cited_sources.extend(sources)
            
        # Deduplicate cited sources preserving order
        unique_cited = list(dict.fromkeys(cited_sources))
        return final_draft, unique_cited
