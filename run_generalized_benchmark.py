import sys
import io

# Ensure UTF-8 output encoding on Windows consoles
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from task5 import summarize_with_reliability
from benchmark_data import SCENARIOS

def run_benchmarks():
    print("=" * 80)
    print(" GENERALIZED AGENTIC BENCHMARK SUITE: TASK 5")
    print(" Verifying Multi-Document Summarization across 3 Diverse Scenarios")
    print("=" * 80)

    for i, scenario in enumerate(SCENARIOS):
        print(f"\n\n{'='*80}")
        print(f" SCENARIO {i+1}: {scenario['name']}")
        print(f"{'='*80}")
        print(f"Query: \"{scenario['query']}\"")
        print(f"Total Evidences Provided: {len(scenario['evidence'])}")

        result = summarize_with_reliability(
            query=scenario['query'], 
            ranked_evidence=scenario['evidence'],
            target_language="hi" if "राम" in scenario['query'] or "सिंधु" in scenario['query'] else "en"
        )

        print("\n--- 🧠 AGENTIC REASONING LOGS ---")
        for log in result.agentic_logs:
            print(f"  {log}")

        print("\n--- 📄 FINAL ANSWER & CITATIONS ---")
        print(f"Answer: {result.answer}")
        print(f"Cited Sources: {result.cited_sources}")

        print("\n--- 🛡️ RELIABILITY ASSESSMENT ---")
        print(f"Rating: {result.reliability.value}")
        print(f"Why: {result.reliability_explanation}")
        
        print("\n--- 🔍 DIAGNOSTICS ---")
        print(f"Source Authority Score: {result.factors.source_authority_score}")
        print(f"India Context Score:    {result.factors.india_context_score}")
        print(f"OCR Quality Score:      {result.factors.ocr_quality_score}")
        print(f"Cross-Source Agreement: {result.factors.cross_source_agreement_score}")

if __name__ == "__main__":
    run_benchmarks()
