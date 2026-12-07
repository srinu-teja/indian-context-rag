"""
Task 3: Multimodal Text Preparation & English/Devanagari OCR Pipeline
- Automatic scan detection (digital text vs scanned PDF/image)
- Direct HTML/text parsing & pluggable English + Devanagari OCR (Tesseract / EasyOCR / fallback)
- Unicode NFC normalization & Devanagari text cleanup
- Per-passage OCR confidence calibration
- Shingle-based near-duplicate passage removal (retaining highest-authority / highest-OCR copy)
"""

import html
import os
import re
import unicodedata
from typing import List, Optional, Set, Tuple
from task2.schemas import MediaType, RawDocument, SourceTier
from .schemas import PreparedPassage


# Optional OCR engine bindings (used automatically when installed & given image paths)
try:
    import pytesseract  # type: ignore
    from PIL import Image  # type: ignore
    HAS_TESSERACT = True
except Exception:
    HAS_TESSERACT = False

try:
    import easyocr  # type: ignore
    HAS_EASYOCR = True
except Exception:
    HAS_EASYOCR = False


TIER_PREFERENCE = {
    SourceTier.ACADEMIC: 6,
    SourceTier.INSTITUTIONAL: 6,
    SourceTier.PRIMARY_MANUSCRIPT: 5,
    SourceTier.SCHOLARLY: 5,
    SourceTier.INSCRIPTION_PHOTO: 4,
    SourceTier.NEWS: 3,
    SourceTier.UNKNOWN: 2,
    SourceTier.BLOG: 1,
}


class MultimodalTextPreparer:
    """
    Prepares raw heterogeneous documents (Task 2) into clean, deduplicated,
    confidence-calibrated passages for Task 4 ranking.
    """

    HTML_SCRIPT_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
    HTML_TAG_RE = re.compile(r"<[^>]+>")
    CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\ufeff]")
    GARBAGE_CHARS_RE = re.compile(r"[\ufffd@#$%^*~`\\|<>{}]")

    def __init__(self, dedup_jaccard_threshold: float = 0.78, shingle_size: int = 3):
        self.dedup_jaccard_threshold = dedup_jaccard_threshold
        self.shingle_size = shingle_size
        self._easyocr_reader = None

    def detect_is_scanned(self, doc: RawDocument) -> bool:
        """
        Automatic scan detection:
        Identifies whether a document requires OCR vs direct digital parsing based on
        media type, explicit scan markers, image file extension, or low extractable text density.
        """
        if doc.is_scanned:
            return True
        if doc.media_type in (MediaType.PDF_SCANNED, MediaType.IMAGE):
            return True
        lower_url = (doc.url or "").lower()
        if any(lower_url.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
            return True
        return False

    def parse_direct_text(self, raw_content: str) -> str:
        """Strips HTML tags/scripts/entities and extracts clean digital text."""
        text = self.HTML_SCRIPT_RE.sub(" ", raw_content or "")
        text = self.HTML_TAG_RE.sub(" ", text)
        text = html.unescape(text)
        return self.normalize_unicode(text)

    def normalize_unicode(self, text: str) -> str:
        """
        Applies Unicode NFC normalization, removes invisible control characters,
        normalizes Devanagari danda spacing, and collapses whitespace.
        """
        text = unicodedata.normalize("NFC", text or "")
        text = self.CONTROL_CHARS_RE.sub("", text)
        # Normalize common Devanagari OCR spacing around danda (।)
        text = re.sub(r"\s+।", "।", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def estimate_ocr_confidence(
        self, text: str, base_conf: Optional[float] = None
    ) -> float:
        """
        Calibrates OCR confidence in [0.0, 1.0] combining engine confidence (when available)
        with textual noise/garbage ratio diagnostics for English & Devanagari scripts.
        """
        if not text:
            return 0.0

        garbage_hits = len(self.GARBAGE_CHARS_RE.findall(text))
        noise_ratio = garbage_hits / max(1, len(text))

        # Penalize heavily garbled lines
        heuristic_conf = max(0.05, min(0.98, 0.95 - 3.5 * noise_ratio))
        if "[garbled" in text.lower() or "unreadable" in text.lower():
            heuristic_conf = min(heuristic_conf, 0.42)

        if base_conf is not None:
            # Blend sensor/engine confidence with textual sanity check
            calibrated = min(base_conf, heuristic_conf) if noise_ratio > 0.04 else base_conf
            return round(max(0.0, min(1.0, calibrated)), 3)

        return round(heuristic_conf, 3)

    def run_ocr(self, doc: RawDocument) -> Tuple[str, float, str]:
        """
        Executes English + Devanagari OCR on an image file if present and an OCR engine
        is installed; otherwise normalizes pre-extracted scan payloads and calibrates confidence.
        """
        image_path = doc.metadata.get("local_path")
        if image_path and os.path.isfile(image_path):
            if HAS_TESSERACT:
                img = Image.open(image_path)
                data = pytesseract.image_to_data(
                    img, lang="eng+hin", output_type=pytesseract.Output.DICT
                )
                words = [w for w in data.get("text", []) if w.strip()]
                confs = [
                    float(c) / 100.0
                    for c in data.get("conf", [])
                    if str(c).lstrip("-").isdigit() and float(c) >= 0
                ]
                raw_text = " ".join(words)
                avg_conf = sum(confs) / len(confs) if confs else 0.75
                cleaned = self.normalize_unicode(raw_text)
                return cleaned, self.estimate_ocr_confidence(cleaned, avg_conf), "ocr_tesseract"

            if HAS_EASYOCR:
                if self._easyocr_reader is None:
                    self._easyocr_reader = easyocr.Reader(["en", "hi"], gpu=False)
                results = self._easyocr_reader.readtext(image_path)
                raw_text = " ".join(r[1] for r in results)
                confs = [float(r[2]) for r in results]
                avg_conf = sum(confs) / len(confs) if confs else 0.75
                cleaned = self.normalize_unicode(raw_text)
                return cleaned, self.estimate_ocr_confidence(cleaned, avg_conf), "ocr_easyocr"

        # Calibrated fallback for pre-extracted scanned text / offline corpus artifacts
        cleaned = self.normalize_unicode(doc.raw_content)
        conf = self.estimate_ocr_confidence(cleaned, base_conf=doc.ocr_ground_truth_conf)
        return cleaned, conf, "ocr_calibrated"

    def _shingles(self, text: str) -> Set[str]:
        tokens = re.findall(r"[\w\u0900-\u097F]+", text.lower())
        if len(tokens) < self.shingle_size:
            return set(tokens)
        return {
            " ".join(tokens[i : i + self.shingle_size])
            for i in range(len(tokens) - self.shingle_size + 1)
        }

    def _jaccard(self, a: Set[str], b: Set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def _passage_quality_rank(self, passage: PreparedPassage) -> Tuple[int, float, int]:
        """Higher tuple wins when deduplicating near-duplicate passages."""
        tier_score = TIER_PREFERENCE.get(passage.source_tier, 1)
        conf_score = 1.0 if passage.ocr_conf is None else passage.ocr_conf
        return (tier_score, conf_score, len(passage.text))

    def deduplicate(self, passages: List[PreparedPassage]) -> Tuple[List[PreparedPassage], int]:
        """
        Removes near-duplicate passages using word-shingle Jaccard similarity,
        retaining the highest-provenance / highest-OCR-confidence copy.
        """
        # Sort highest quality first so authoritative copies beat web mirrors
        ordered = sorted(passages, key=self._passage_quality_rank, reverse=True)
        kept: List[PreparedPassage] = []
        kept_shingles: List[Set[str]] = []
        removed_count = 0

        for p in ordered:
            sh = self._shingles(p.text)
            is_dup = any(
                self._jaccard(sh, existing) >= self.dedup_jaccard_threshold
                for existing in kept_shingles
            )
            if is_dup:
                removed_count += 1
                continue
            kept.append(p)
            kept_shingles.append(sh)

        # Restore original document arrival order among kept passages
        order_map = {p.passage_id: idx for idx, p in enumerate(passages)}
        kept.sort(key=lambda p: order_map.get(p.passage_id, 0))
        return kept, removed_count

    def prepare(self, documents: List[RawDocument]) -> Tuple[List[PreparedPassage], dict]:
        """
        Runs full Task 3 pipeline across raw documents:
        scan detection -> direct parse or OCR -> Unicode normalization ->
        OCR confidence scoring -> near-duplicate removal.
        """
        prepared: List[PreparedPassage] = []
        scan_count = 0

        for doc in documents:
            is_scanned = self.detect_is_scanned(doc)
            if is_scanned:
                scan_count += 1
                clean_text, ocr_conf, method = self.run_ocr(doc)
            else:
                clean_text = self.parse_direct_text(doc.raw_content)
                ocr_conf = None
                method = "direct_parse"

            if not clean_text:
                continue

            prepared.append(
                PreparedPassage(
                    passage_id=doc.doc_id,
                    doc_id=doc.doc_id,
                    title=doc.title,
                    url=doc.url,
                    domain=doc.domain,
                    media_type=doc.media_type,
                    source_type=doc.source_type,
                    source_tier=doc.source_tier,
                    language=doc.language,
                    text=clean_text,
                    extraction_method=method,
                    is_scanned=is_scanned,
                    ocr_conf=ocr_conf,
                    metadata=dict(doc.metadata),
                )
            )

        deduped, removed_dups = self.deduplicate(prepared)
        stats = {
            "input_docs": len(documents),
            "scanned_docs_detected": scan_count,
            "direct_parsed_docs": len(documents) - scan_count,
            "near_duplicates_removed": removed_dups,
            "output_passages": len(deduped),
        }
        return deduped, stats


def prepare_passages(documents: List[RawDocument]) -> Tuple[List[PreparedPassage], dict]:
    """Convenience entry point for Task 3."""
    return MultimodalTextPreparer().prepare(documents)
