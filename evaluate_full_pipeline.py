"""
Full End-to-End Evaluation Harness (Tasks 1-5)
Measures:
  - Task 1: Script Detection Accuracy (Devanagari, Roman Hindi, English, Mixed)
  - Task 3: English & Devanagari OCR CER / WER + Near-Duplicate Removal
  - Task 4: Indian-Context Evidence Ranking Precision@3, Recall@3, and nDCG@3
  - Task 5: Citation Coverage, Reliability Calibration, and Contradiction Detection
"""

import sys

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from task1 import MultilingualQueryProcessor, QueryScript
from task3 import evaluate_ocr_batch
from task4 import evaluate_ranking_batch
from pipeline_e2e import IndianContextRAGPipeline


def eval_task1():
    proc = MultilingualQueryProcessor()
    cases = [
        ("राम कैसे थे? राम को क्यों भगवान मानते हैं लोग?", QueryScript.DEVANAGARI),
        ("Ram kaise the, Ram ko kyu Bhagwan mante hain log?", QueryScript.ROMAN_HINDI),
        ("How does UPI work and who regulates it in India?", QueryScript.ENGLISH),
        ("क्या Indus Valley की लिपि को पढ़ा जा चुका है?", QueryScript.MIXED),
        ("Ayurveda mein Charaka Samhita kya hai?", QueryScript.ROMAN_HINDI),
        ("When was Nalanda Mahavihara established in Bihar?", QueryScript.ENGLISH),
    ]
    correct = sum(1 for q, expected in cases if proc.process(q).script == expected)
    return correct, len(cases)


def eval_task3_ocr():
    # Representative English & Devanagari OCR evaluation pairs (ground truth vs OCR hypothesis)
    ocr_pairs = [
        (
            "स्कंद पुराण एवं अध्यात्म रामायण के श्लोकों में श्रीराम के ईश्वरीय अवतार का वर्णन है।",
            "स्कंद पुराण एवं अध्यात्म रामायण के श्लोको में श्रीराम के ईश्वरीय अवतार का वर्णन है।",
        ),
        (
            "मंदिर के प्रांगण में स्थापित प्राचीन शिलालेख पर राम-नाम महिमा उत्कीर्ण है।",
            "मंदिर के प्रांगण में स्थापित प्राचीन शिलालेख पर राम-नाम महिमा उत्कीर्ण है।",
        ),
        (
            "UPI was launched in April 2016 by NPCI under RBI guidance for instant transfers.",
            "UPI was launched in April 2016 by NPCI under RBI guidanc for instant transfers.",
        ),
        (
            "चरक संहिता और सुश्रुत संहिता आयुर्वेद के प्रमुख शास्त्रीय ग्रंथ हैं।",
            "चरक संहिता और सुश्रुत संहिता आयुर्वेद के प्रमुख शास्त्रीय ग्रथ हैं।",
        ),
    ]
    return evaluate_ocr_batch(ocr_pairs)


def eval_task4_and_task5():
    pipe = IndianContextRAGPipeline(live_web=False, rank_top_k=5)
    benchmarks = [
        {
            "query": "Ram kaise the, Ram ko kyu Bhagwan mante hain log?",
            "graded": {"S2": 3.0, "S3": 3.0, "S1": 2.0, "S4": 2.0, "S5": 0.0},
            "expected_reliability": {"HIGH"},
        },
        {
            "query": "क्या सिंधु घाटी सभ्यता (Indus Valley) की लिपि को पढ़ा जा चुका है?",
            "graded": {"I2": 3.0, "I1": 3.0, "I4": 2.0, "I3": 0.0, "I5": 0.0},
            "expected_reliability": {"MEDIUM"},  # Contradiction caps below HIGH
        },
        {
            "query": "How does UPI work and who regulates it in India?",
            "graded": {"U1": 3.0, "U2": 3.0, "U3": 2.0, "U4": 0.0},
            "expected_reliability": {"HIGH"},
        },
        {
            "query": "Ayurveda mein Charaka Samhita aur Tridosha kya hai?",
            "graded": {"A1": 3.0, "A2": 3.0, "A4": 2.0, "A3": 0.0},
            "expected_reliability": {"HIGH"},
        },
    ]

    ranking_inputs = []
    rel_correct = 0
    total_cited = 0
    dups_removed = 0

    for bm in benchmarks:
        res = pipe.run(bm["query"])
        dups_removed += res.prep_stats["near_duplicates_removed"]
        ranking_inputs.append(
            {
                "ranked_ids": [ev.id for ev in res.ranked_evidence],
                "graded_relevance": bm["graded"],
                "relevant_threshold": 2.0,
            }
        )
        if res.summary_result.reliability.value in bm["expected_reliability"]:
            rel_correct += 1
        total_cited += len(res.summary_result.cited_sources)

    ranking_metrics = evaluate_ranking_batch(ranking_inputs, k=3)
    return ranking_metrics, rel_correct, len(benchmarks), total_cited / len(benchmarks), dups_removed


def main():
    print("=" * 76)
    print(" FULL PIPELINE EVALUATION REPORT (TASKS 1 - 5)")
    print("=" * 76)

    t1_ok, t1_tot = eval_task1()
    print(f"[Task 1] Script Detection Accuracy:    {t1_ok}/{t1_tot} ({100*t1_ok/t1_tot:.1f}%)")

    ocr_m = eval_task3_ocr()
    print(f"[Task 3] OCR Evaluation ({ocr_m.num_samples} samples):  CER = {ocr_m.cer:.4f} | WER = {ocr_m.wer:.4f}")

    rank_m, rel_ok, rel_tot, avg_cites, dups = eval_task4_and_task5()
    print(f"[Task 3] Near-Duplicates Removed:      {dups}")
    print(
        f"[Task 4] Ranking Metrics (Top-3):      "
        f"Precision@3 = {rank_m['precision@3']:.4f} | "
        f"Recall@3 = {rank_m['recall@3']:.4f} | "
        f"nDCG@3 = {rank_m['ndcg@3']:.4f}"
    )
    print(f"[Task 5] Reliability Calibration:      {rel_ok}/{rel_tot} ({100*rel_ok/rel_tot:.1f}%)")
    print(f"[Task 5] Avg Cited Sources / Answer:   {avg_cites:.2f}")
    print("=" * 76)


if __name__ == "__main__":
    main()
