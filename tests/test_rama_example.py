"""
Unit Tests for Task 5: Testing the Rama Benchmark Query (PDF Pages 6 & 7)
Verifies:
1. Handling of S1-S5 sources.
2. Down-weighting of anonymous blog (S5).
3. Interpretable reliability scoring (HIGH) and Why explanation.
4. Correct source citation generation.
"""

import unittest
import sys

# Ensure UTF-8 output encoding on Windows consoles
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from task5 import (
    EvidencePassage,
    summarize_with_reliability,
    ReliabilityRating,
    Task5Pipeline,
    EvidenceSelector,
)


class TestTask5RamaBenchmark(unittest.TestCase):

    def setUp(self):
        self.query_devanagari = "राम कैसे थे? राम को क्यों भगवान मानते हैं लोग?"
        self.query_roman = "Ram kaise the, Ram ko kyu Bhagwan mante hain log?"

        # Sources directly from Page 6 table
        self.evidence_s1_s5 = [
            EvidencePassage(
                id="S1",
                text="Academic study of the Ramayana examining Rama's role as a moral exemplar in Sanskrit epic literature and comparative religion.",
                source_type="English academic source",
                query_rel=0.88,
                india_rel=0.62,
                source_signal="High",
                ocr_conf=None,
                language="en",
            ),
            EvidencePassage(
                id="S2",
                text="वाल्मीकि रामायण और रामचरितमानस में राम को मर्यादा पुरुषोत्तम और धर्म के साक्षात विग्रह के रूप में निरूपित किया गया है।",
                source_type="Indian scholarly Hindi source",
                query_rel=0.94,
                india_rel=0.95,
                source_signal="High",
                ocr_conf=None,
                language="hi",
            ),
            EvidencePassage(
                id="S3",
                text="स्कंद पुराण एवं अध्यात्म रामायण के श्लोकों में श्रीराम के ईश्वरीय अवतार और जन-कल्याणकारी स्वरूप का विस्तृत वर्णन।",
                source_type="Scanned Sanskrit/Hindi book page",
                query_rel=0.86,
                india_rel=0.97,
                source_signal="High",  # Medium/High in table
                ocr_conf=0.93,
                language="sa",
            ),
            EvidencePassage(
                id="S4",
                text="मंदिर के प्रांगण में स्थापित प्राचीन शिलालेख पर उत्कीर्ण राम-नाम महिमा एवं पूजा विधान।",
                source_type="Temple photograph with Devanagari board",
                query_rel=0.58,
                india_rel=0.88,
                source_signal="Medium",
                ocr_conf=0.89,
                language="hi",
            ),
            EvidencePassage(
                id="S5",
                text="राम के बारे में अनौपचारिक व्यक्तिगत विचार और ब्लॉग पोस्ट बिना किसी ऐतिहासिक या शास्त्रीय संदर्भ के।",
                source_type="Anonymous high-overlap blog",
                query_rel=0.90,
                india_rel=0.96,
                source_signal="Low",  # Low source credibility
                ocr_conf=None,
                language="hi",
            ),
        ]

    def test_s5_anonymous_blog_downweighted(self):
        """Verify S5 is downweighted by EvidenceSelector due to low source signal."""
        selector = EvidenceSelector(max_passages=3)
        priority_s2 = selector.compute_composite_priority(self.evidence_s1_s5[1])
        priority_s5 = selector.compute_composite_priority(self.evidence_s1_s5[4])
        self.assertGreater(
            priority_s2,
            priority_s5,
            "Indian scholarly source (S2) must have higher priority than anonymous blog (S5)",
        )

    def test_summarize_with_reliability_output_structure(self):
        """Verify complete pipeline returns expected schema and fields."""
        result = summarize_with_reliability(
            query=self.query_devanagari,
            ranked_evidence=self.evidence_s1_s5,
        )

        self.assertIsNotNone(result.answer)
        self.assertTrue(len(result.answer) > 20)
        self.assertIn(result.reliability, [ReliabilityRating.HIGH, ReliabilityRating.MEDIUM])
        self.assertTrue(len(result.cited_sources) >= 2)
        self.assertIn("S2", result.cited_sources, "Core Indic scholarly source S2 must be cited")

    def test_reliability_explanation_matches_guidelines(self):
        """Verify the 'Why:' explanation mentions independent sources, India context, and OCR."""
        result = summarize_with_reliability(
            query=self.query_devanagari,
            ranked_evidence=self.evidence_s1_s5,
        )

        why = result.reliability_explanation.lower()
        self.assertTrue(
            "independent" in why or "sources" in why,
            "Explanation should mention source support",
        )
        self.assertTrue(
            "india" in why or "context" in why,
            "Explanation should mention India context",
        )
        self.assertTrue(
            "ocr" in why,
            "Explanation should assess OCR confidence",
        )

    def test_low_ocr_confidence_penalizes_reliability(self):
        """Verify that degraded OCR confidence lowers the overall score."""
        degraded_evidence = [
            EvidencePassage(
                id="S3_bad",
                text="विकृत पाठ जो स्पष्ट नहीं पढ़ा जा सकता...",
                source_type="Scanned Sanskrit/Hindi book page",
                query_rel=0.85,
                india_rel=0.90,
                source_signal="Low",
                ocr_conf=0.45,  # very low OCR confidence
                language="hi",
            )
        ]
        result = summarize_with_reliability(
            query="परीक्षण प्रश्न",
            ranked_evidence=degraded_evidence,
        )
        self.assertEqual(result.reliability, ReliabilityRating.LOW)
        self.assertIn("low ocr confidence", result.reliability_explanation.lower())


if __name__ == "__main__":
    unittest.main()
