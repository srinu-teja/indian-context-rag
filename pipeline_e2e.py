"""
End-to-End Pipeline: Indian-Context-Aware Multilingual & Multimodal Web Retrieval & Summarization
Connects all five stages:
  Task 1: Multilingual Query Understanding (Devanagari, Roman Hindi, English) & Cross-Lingual Expansion
  Task 2: Dynamic Web & Multimodal Document Collection with Metadata Provenance
  Task 3: Multimodal Text Preparation, English/Devanagari OCR, Confidence Scoring & Deduplication
  Task 4: Indian-Context Evidence Ranking (Multilingual Embeddings + Indic Cues + Decoupled Reliability)
  Task 5: Multi-Document Summarization (Open-MDS workflow) & Interpretable Reliability Assessment
"""

import argparse
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

# Ensure UTF-8 console output on Windows
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from task1 import MultilingualQueryProcessor, QueryAnalysis
from task2 import MultimodalWebRetriever, RawDocument
from task3 import MultimodalTextPreparer, PreparedPassage
from task4 import IndianContextRanker
from task5 import EvidencePassage, SummaryResult, Task5Pipeline


@dataclass
class EndToEndResult:
    """Complete traceable output across Tasks 1 through 5."""

    query_analysis: QueryAnalysis
    raw_documents: List[RawDocument]
    prepared_passages: List[PreparedPassage]
    prep_stats: Dict[str, int]
    ranked_evidence: List[EvidencePassage]
    summary_result: SummaryResult


class IndianContextRAGPipeline:
    """Unified Tasks 1-5 orchestrator."""

    def __init__(
        self,
        live_web: bool = False,
        use_transformer_embeddings: bool = False,
        max_retrieve_docs: int = 10,
        rank_top_k: int = 5,
    ):
        self.query_processor = MultilingualQueryProcessor()
        self.retriever = MultimodalWebRetriever(live_web=live_web)
        self.preparer = MultimodalTextPreparer()
        from task4.embedder import MultilingualEmbedder

        self.ranker = IndianContextRanker(
            embedder=MultilingualEmbedder(use_transformer=use_transformer_embeddings)
        )
        self.task5 = Task5Pipeline()
        self.max_retrieve_docs = max_retrieve_docs
        self.rank_top_k = rank_top_k

    def run(self, raw_query: str, target_language: Optional[str] = None) -> EndToEndResult:
        # Task 1: Script detection, normalization & cross-lingual expansion
        q_analysis = self.query_processor.process(raw_query)

        # Task 2: Multimodal web/corpus retrieval with metadata provenance
        raw_docs = self.retriever.retrieve(q_analysis, max_docs=self.max_retrieve_docs)

        # Task 3: Scan detection, direct parsing / OCR, Unicode cleanup & deduplication
        prepared, prep_stats = self.preparer.prepare(raw_docs)

        # Task 4: Indian-context evidence ranking (decoupled relevance vs reliability)
        ranked = self.ranker.rank(q_analysis, prepared, top_k=self.rank_top_k)

        # Task 5: Open-MDS multi-document synthesis & interpretable reliability report
        summary = self.task5.run(
            query=q_analysis.normalized_query,
            ranked_evidence=ranked,
            target_language=target_language or q_analysis.target_language,
        )

        return EndToEndResult(
            query_analysis=q_analysis,
            raw_documents=raw_docs,
            prepared_passages=prepared,
            prep_stats=prep_stats,
            ranked_evidence=ranked,
            summary_result=summary,
        )


def run_end_to_end(
    query: str, live_web: bool = False, top_k: int = 5
) -> EndToEndResult:
    """Standard single-call entry point for the full 5-task pipeline."""
    return IndianContextRAGPipeline(live_web=live_web, rank_top_k=top_k).run(query)


def print_trace(result: EndToEndResult) -> None:
    qa = result.query_analysis
    print("=" * 80)
    print(f" QUERY: {qa.raw_query}")
    print("=" * 80)
    print(f"[Task 1] Script: {qa.script.value} | Target Lang: {qa.target_language} | India-Context: {qa.is_indian_context_query}")
    print(f"         Normalized:  {qa.normalized_query}")
    print(f"         Devanagari:  {qa.devanagari_query}")
    print(f"         English Exp: {qa.english_query}")

    print(f"\n[Task 2] Retrieved {len(result.raw_documents)} multimodal artifacts:")
    for d in result.raw_documents:
        print(f"         - {d.doc_id:<6} | {d.media_type.value:<11} | {d.source_tier.value:<18} | {d.domain}")

    st = result.prep_stats
    print(
        f"\n[Task 3] Prepared {st['output_passages']} passages "
        f"(scanned={st['scanned_docs_detected']}, direct={st['direct_parsed_docs']}, "
        f"near-dups removed={st['near_duplicates_removed']})"
    )

    print("\n[Task 4] Ranked Evidence (Relevance decoupled from Source Signal):")
    print(f"         {'ID':<5} | {'Q-Rel':<6} | {'Ind-Rel':<7} | {'Signal':<7} | {'OCR':<5} | Source Type")
    for ev in result.ranked_evidence:
        ocr_s = f"{ev.ocr_conf:.2f}" if ev.ocr_conf is not None else "  —  "
        print(f"         {ev.id:<5} | {ev.query_rel:<6.2f} | {ev.india_rel:<7.2f} | {ev.source_signal:<7} | {ocr_s:<5} | {ev.source_type}")

    print("\n[Task 5] Final Synthesized Answer & Interpretable Reliability:")
    print("-" * 80)
    print(result.summary_result.to_formatted_display())
    print("-" * 80)


def main():
    parser = argparse.ArgumentParser(description="Indian-Context Multilingual & Multimodal RAG Pipeline (Tasks 1-5)")
    parser.add_argument("--query", type=str, help="Query in Hindi (Devanagari), Roman Hindi, or English")
    parser.add_argument("--live-web", action="store_true", help="Also query live Hindi & English Wikipedia APIs")
    parser.add_argument("--demo", action="store_true", help="Run multi-script showcase across 3 benchmark queries")
    args = parser.parse_args()

    pipeline = IndianContextRAGPipeline(live_web=args.live_web)

    if args.query:
        res = pipeline.run(args.query)
        print_trace(res)
    else:
        demo_queries = [
            "Ram kaise the, Ram ko kyu Bhagwan mante hain log?",
            "क्या सिंधु घाटी सभ्यता की लिपि को पढ़ा जा चुका है?",
            "How does UPI work and who regulates it in India?",
        ]
        for q in demo_queries:
            res = pipeline.run(q)
            print_trace(res)
            print()


if __name__ == "__main__":
    main()
