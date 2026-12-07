"""
Task 5 End-to-End Pipeline
Multi-Document Summarization, Reliability Assessment & Integration
Primary Integration Component (Meda Srinivas Teja & Akshay)
"""

import concurrent.futures
from typing import List, Optional
from .schemas import (
    EvidencePassage,
    SummaryResult,
    ReliabilityRating,
)
from .agentic_llm import AgentSystem
from .evidence_selector import EvidenceSelector
from .summarizer import MultiDocumentSummarizer
from .reliability_assessor import ReliabilityAssessor


class Task5Pipeline:
    """
    End-to-End Agentic Pipeline connecting Evidence Selection,
    Multi-Document Summarization, and Interpretable Reliability Assessment.
    Now running Summarization and Reliability in PARALLEL.
    """

    def __init__(
        self,
        agent_system: Optional[AgentSystem] = None,
        selector: Optional[EvidenceSelector] = None,
        summarizer: Optional[MultiDocumentSummarizer] = None,
        assessor: Optional[ReliabilityAssessor] = None,
    ):
        self.agent_system = agent_system or AgentSystem()
        self.selector = selector or EvidenceSelector(agent_system=self.agent_system)
        self.summarizer = summarizer or MultiDocumentSummarizer(agent_system=self.agent_system)
        self.assessor = assessor or ReliabilityAssessor(agent_system=self.agent_system)

    def run(
        self,
        query: str,
        ranked_evidence: List[EvidencePassage],
        target_language: Optional[str] = None,
    ) -> SummaryResult:
        """
        Executes the Agentic Task 5 workflow:
        1. Select diverse evidence (Sequential).
        2. PARALLEL: 
           Branch A: Synthesize multi-document answer via Drafting + Critic agents.
           Branch B: Assess interpretable reliability via Semantic Contradiction agent.
        """
        self.agent_system.clear_logs()

        # Step 1: Diverse Evidence Selection (Sequential, as it filters inputs for the next steps)
        selected_evidence = self.selector.select_evidence(ranked_evidence)
        if not selected_evidence:
            return SummaryResult(
                query=query, answer="No evidence found.", target_language=target_language or "en",
                cited_sources=[], reliability=ReliabilityRating.LOW, reliability_explanation="No evidence.",
                factors=None, used_passages=[], agentic_logs=list(self.agent_system.agent_logs)
            )

        # Step 2: Parallel Execution of Summarization and Reliability Assessment
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            # Branch A: Summarization (Drafting -> Critic)
            future_summary = executor.submit(
                self.summarizer.summarize,
                query=query,
                passages=selected_evidence,
                target_language=target_language
            )
            
            # Branch B: Reliability (Semantic Contradiction)
            # Evaluates the whole selected pool to judge overall context reliability
            future_reliability = executor.submit(
                self.assessor.assess_reliability,
                passages=selected_evidence
            )

            # Wait for both branches to complete
            answer_text, cited_ids = future_summary.result()
            rating, explanation, factors = future_reliability.result()

        used_passages = [p for p in selected_evidence if p.id in cited_ids]
        if not used_passages:
            used_passages = selected_evidence

        detected_lang = target_language or self.summarizer._detect_query_language(query)

        return SummaryResult(
            query=query,
            answer=answer_text,
            target_language=detected_lang,
            cited_sources=cited_ids,
            reliability=rating,
            reliability_explanation=explanation,
            factors=factors,
            used_passages=used_passages,
            agentic_logs=list(self.agent_system.agent_logs)
        )


def summarize_with_reliability(
    query: str,
    ranked_evidence: List[EvidencePassage],
    target_language: Optional[str] = None,
) -> SummaryResult:
    """
    Standard callable API function mandated by project requirements (Page 6).
    Signature: answer = summarize_with_reliability(query, ranked_evidence)
    """
    pipeline = Task5Pipeline()
    return pipeline.run(
        query=query,
        ranked_evidence=ranked_evidence,
        target_language=target_language,
    )
