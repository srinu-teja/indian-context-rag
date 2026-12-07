"""
Comprehensive Unit & Integration Tests for the Full End-to-End Pipeline (Tasks 1-5)
Verifies:
  - Task 1: Devanagari, Roman Hindi, English, and Mixed script detection + cross-lingual expansion
  - Task 2: Multimodal retrieval (webpages, PDFs, scanned books, images) + domain provenance
  - Task 3: Automatic scan detection, Unicode normalization, OCR confidence, deduplication, CER/WER
  - Task 4: Multilingual embeddings, decoupled relevance vs reliability, Precision@K & nDCG@K
  - Task 5 + E2E: Multi-document cited synthesis, contradiction capping, and low-OCR rejection
"""

import unittest
from task1 import MultilingualQueryProcessor, QueryScript
from task2 import MultimodalWebRetriever, MediaType, SourceTier, classify_domain_provenance
from task3 import MultimodalTextPreparer, compute_cer, compute_wer, evaluate_ocr_batch
from task4 import IndianContextRanker, precision_at_k, ndcg_at_k
from task5 import ReliabilityRating
from pipeline_e2e import IndianContextRAGPipeline, run_end_to_end


class TestTask1QueryProcessor(unittest.TestCase):
    def setUp(self):
        self.proc = MultilingualQueryProcessor()

    def test_script_detection_all_variants(self):
        self.assertEqual(
            self.proc.process("राम कैसे थे? राम को क्यों भगवान मानते हैं लोग?").script,
            QueryScript.DEVANAGARI,
        )
        self.assertEqual(
            self.proc.process("Ram kaise the, Ram ko kyu Bhagwan mante hain log?").script,
            QueryScript.ROMAN_HINDI,
        )
        self.assertEqual(
            self.proc.process("How does UPI work and who regulates it?").script,
            QueryScript.ENGLISH,
        )
        self.assertEqual(
            self.proc.process("क्या Indus Valley की लिपि पढ़ी गई है?").script,
            QueryScript.MIXED,
        )

    def test_roman_spelling_normalization_and_expansion(self):
        qa = self.proc.process("Raam kese the, kyo bhagwaan maante hain log?")
        self.assertIn("kyun", qa.normalized_query.lower())
        self.assertIn("kaise", qa.normalized_query.lower())
        self.assertTrue(any("राम" in q for q in qa.expanded_queries))
        self.assertTrue(any("Ramayana" in q for q in qa.expanded_queries))
        self.assertTrue(qa.is_indian_context_query)


class TestTask2AndTask3MultimodalPrep(unittest.TestCase):
    def test_domain_provenance_classification(self):
        _, tier_gov, _ = classify_domain_provenance("https://rbi.org.in/circular.pdf")
        _, tier_blog, _ = classify_domain_provenance("https://random.blogspot.com/post")
        self.assertEqual(tier_gov, SourceTier.INSTITUTIONAL)
        self.assertEqual(tier_blog, SourceTier.BLOG)

    def test_scan_detection_and_near_duplicate_removal(self):
        qa = MultilingualQueryProcessor().process("Ram kaise the, Ram ko kyu Bhagwan mante hain log?")
        raw_docs = MultimodalWebRetriever(live_web=False).retrieve(qa)
        # Corpus includes S2 and S2_dup mirror plus scanned S3 & image S4
        self.assertTrue(any(d.doc_id == "S2_dup" for d in raw_docs))

        prepared, stats = MultimodalTextPreparer().prepare(raw_docs)
        self.assertGreaterEqual(stats["scanned_docs_detected"], 2)
        self.assertGreaterEqual(stats["near_duplicates_removed"], 1)
        kept_ids = {p.passage_id for p in prepared}
        self.assertIn("S2", kept_ids, "Authoritative scholarly S2 must beat web mirror S2_dup")
        self.assertNotIn("S2_dup", kept_ids)

        # Verify OCR confidence is populated ONLY for scanned docs
        for p in prepared:
            if p.is_scanned:
                self.assertIsNotNone(p.ocr_conf)
            else:
                self.assertIsNone(p.ocr_conf)

    def test_cer_and_wer_metrics(self):
        self.assertEqual(compute_cer("रामचरितमानस", "रामचरितमानस"), 0.0)
        self.assertEqual(compute_wer("Indian scholarly source", "Indian scholarly source"), 0.0)
        self.assertGreater(compute_cer("Ramayana", "Ramayan"), 0.0)
        self.assertAlmostEqual(compute_wer("one two three four", "one two X four"), 0.25)

        batch = evaluate_ocr_batch([("abc def", "abc def"), ("राम नाम", "राम नान")])
        self.assertEqual(batch.num_samples, 2)
        self.assertGreater(batch.cer, 0.0)
        self.assertLess(batch.cer, 0.3)


class TestTask4RankingAndMetrics(unittest.TestCase):
    def test_decoupled_relevance_and_primary_source_prioritization(self):
        qa = MultilingualQueryProcessor().process("Ram kaise the, Ram ko kyu Bhagwan mante hain log?")
        raw = MultimodalWebRetriever(live_web=False).retrieve(qa)
        prepared, _ = MultimodalTextPreparer().prepare(raw)
        ranked = IndianContextRanker().rank(qa, prepared)

        ids = [ev.id for ev in ranked]
        # Scholarly S2 and archival Sanskrit scan S3 must outrank anonymous blog S5
        self.assertLess(ids.index("S2"), ids.index("S5"))
        self.assertLess(ids.index("S3"), ids.index("S5"))

        # Verify decoupling: S5 still retains high india_rel, yet source_signal is Low
        s5 = next(ev for ev in ranked if ev.id == "S5")
        self.assertGreaterEqual(s5.india_rel, 0.65)
        self.assertEqual(s5.source_signal, "Low")

        # Verify Precision@3 & nDCG@3
        p3 = precision_at_k(ids, {"S1", "S2", "S3", "S4"}, k=3)
        n3 = ndcg_at_k(ids, {"S2": 3.0, "S3": 3.0, "S1": 2.0, "S4": 2.0, "S5": 0.0}, k=3)
        self.assertEqual(p3, 1.0)
        self.assertGreaterEqual(n3, 0.90)


class TestEndToEndPipeline(unittest.TestCase):
    def test_e2e_roman_hindi_rama_query(self):
        res = run_end_to_end("Ram kaise the, Ram ko kyu Bhagwan mante hain log?")
        self.assertEqual(res.query_analysis.target_language, "hi")
        self.assertEqual(res.summary_result.reliability, ReliabilityRating.HIGH)
        self.assertGreaterEqual(len(res.summary_result.cited_sources), 2)
        self.assertIn("S2", res.summary_result.cited_sources)

    def test_e2e_indus_dispute_detects_contradiction_and_discards_bad_ocr(self):
        res = run_end_to_end("क्या सिंधु घाटी सभ्यता की लिपि को पढ़ा जा चुका है?")
        # Contradiction between ASI undeciphered consensus and decipherment claims caps below HIGH
        self.assertTrue(res.summary_result.factors.unresolved_contradictions_detected)
        self.assertNotEqual(res.summary_result.reliability, ReliabilityRating.HIGH)
        # Degraded OCR doc I3 (conf=0.38) should be rejected by OCR Evaluator Agent
        self.assertNotIn("I3", res.summary_result.cited_sources)

    def test_e2e_english_upi_query(self):
        res = IndianContextRAGPipeline(live_web=False).run(
            "How does UPI work and who regulates it in India?"
        )
        self.assertEqual(res.query_analysis.target_language, "en")
        self.assertEqual(res.summary_result.reliability, ReliabilityRating.HIGH)
        self.assertIn("U1", res.summary_result.cited_sources)
        self.assertIn("U2", res.summary_result.cited_sources)


if __name__ == "__main__":
    unittest.main()
