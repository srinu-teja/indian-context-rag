"""Data schemas for Task 3: Multimodal Text Preparation & OCR."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from task2.schemas import MediaType, SourceTier


@dataclass
class PreparedPassage:
    """Cleaned, normalized, deduplicated passage ready for Task 4 ranking."""

    passage_id: str
    doc_id: str
    title: str
    url: str
    domain: str
    media_type: MediaType
    source_type: str
    source_tier: SourceTier
    language: str
    text: str
    extraction_method: str  # 'direct_parse' | 'ocr_tesseract' | 'ocr_easyocr' | 'ocr_calibrated'
    is_scanned: bool
    ocr_conf: Optional[float]  # None if direct text, [0.0, 1.0] if OCR-extracted
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OcrEvalMetrics:
    """Aggregate Character Error Rate (CER) and Word Error Rate (WER) evaluation report."""

    cer: float
    wer: float
    total_ref_chars: int
    total_ref_words: int
    total_char_edits: int
    total_word_edits: int
    num_samples: int
