"""
Interactive Demonstration Script for Task 5
Indian-Context-Aware Multilingual and Multimodal Web Retrieval & Summarization
Run: python demo.py
"""

import sys

# Ensure UTF-8 output encoding on Windows consoles
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from task5 import (
    EvidencePassage,
    summarize_with_reliability,
)


def run_demo():
    print("=" * 75)
    print(" TASK 5 DEMO: Multi-Document Summarization & Reliability Assessment")
    print(" Team: Meda Srinivas Teja (230041022) & Akshay (230041039)")
    print("=" * 75)

    # 1. Benchmark Query from PDF
    query = "राम कैसे थे? राम को क्यों भगवान मानते हैं लोग?"
    roman_query = "Ram kaise the, Ram ko kyu Bhagwan mante hain log?"
    print(f"\n[1] User Query (Devanagari): \"{query}\"")
    print(f"    Equivalent Roman Hindi:   \"{roman_query}\"\n")

    # 2. Retrieved & Ranked Evidence Passages (S1 to S5 from Page 6)
    ranked_evidence = [
        EvidencePassage(
            id="S1",
            text="Academic study examining Rama's ethical and literary depiction in Sanskrit epics, emphasizing comparative perspectives.",
            source_type="English academic source",
            query_rel=0.88,
            india_rel=0.62,
            source_signal="High",
            ocr_conf=None,
            language="en",
        ),
        EvidencePassage(
            id="S2",
            text="वाल्मीकि रामायण और रामचरितमानस में राम को मर्यादा पुरुषोत्तम और धर्म के साक्षात स्वरूप के रूप में समझाया गया है।",
            source_type="Indian scholarly Hindi source",
            query_rel=0.94,
            india_rel=0.95,
            source_signal="High",
            ocr_conf=None,
            language="hi",
        ),
        EvidencePassage(
            id="S3",
            text="स्कंद पुराण एवं अध्यात्म रामायण के दुर्लभ स्कैन अंश: श्रीराम के दिव्य स्वरूप एवं जन-कल्याणकारी आदर्शों का वर्णन।",
            source_type="Scanned Sanskrit/Hindi book page",
            query_rel=0.86,
            india_rel=0.97,
            source_signal="High",
            ocr_conf=0.93,
            language="sa",
        ),
        EvidencePassage(
            id="S4",
            text="मंदिर शिलालेख और फलक: सदियों से चली आ रही राम पूजा परंपरा और लोक आस्था का अभिलेखीय साक्ष्य।",
            source_type="Temple photograph with Devanagari board",
            query_rel=0.58,
            india_rel=0.88,
            source_signal="Medium",
            ocr_conf=0.89,
            language="hi",
        ),
        EvidencePassage(
            id="S5",
            text="अनाम इंटरनेट ब्लॉग: व्यक्तिगत विचार और राय।",
            source_type="Anonymous high-overlap blog",
            query_rel=0.90,
            india_rel=0.96,
            source_signal="Low",
            ocr_conf=None,
            language="hi",
        ),
    ]

    print("[2] Received Heterogeneous Evidence (from Tasks 1-4):")
    print("-" * 75)
    print(f"{'ID':<4} | {'Source Type':<35} | {'Q-Rel':<6} | {'Ind-Rel':<7} | {'Signal':<7} | {'OCR Conf'}")
    print("-" * 75)
    for p in ranked_evidence:
        ocr_str = f"{p.ocr_conf:.2f}" if p.ocr_conf is not None else "—"
        print(f"{p.id:<4} | {p.source_type:<35} | {p.query_rel:<6.2f} | {p.india_rel:<7.2f} | {p.source_signal:<7} | {ocr_str}")
    print("-" * 75)

    print("\n[3] Executing Agentic Workflow: summarize_with_reliability(query, ranked_evidence)...")
    result = summarize_with_reliability(query, ranked_evidence, target_language="hi")

    print("\n" + "=" * 75)
    print(" 🧠 AGENTIC REASONING LOGS (Live Agent Thoughts):")
    print("=" * 75)
    for log in result.agentic_logs:
        print(f"  {log}")

    print("\n" + "=" * 75)
    print(" FINAL SYSTEM OUTPUT (Formatted as per Project Specification Page 7):")
    print("=" * 75)
    print(result.to_formatted_display())
    print("=" * 75)

    print("\n[4] Diagnostic Factor Breakdown (Interpretable Assessment):")
    print(f"  • Source Authority Score:        {result.factors.source_authority_score} / 1.00")
    print(f"  • Indian Context Relevance:     {result.factors.india_context_score} / 1.00")
    print(f"  • OCR Quality Score:            {result.factors.ocr_quality_score} / 1.00")
    print(f"  • Cross-Source Agreement Score: {result.factors.cross_source_agreement_score} / 1.00")
    print(f"  • Unresolved Contradictions:    {result.factors.unresolved_contradictions_detected}")
    print(f"  • Agent Semantic Analysis:      {result.factors.semantic_analysis_reasoning}")
    print("-" * 75)


if __name__ == "__main__":
    run_demo()
