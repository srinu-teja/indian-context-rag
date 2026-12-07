"""
Task 3: Multimodal Text Preparation, English & Devanagari OCR, Deduplication & CER/WER
"""

from .schemas import PreparedPassage, OcrEvalMetrics
from .metrics import compute_cer, compute_wer, evaluate_ocr_batch
from .ocr_and_prep import MultimodalTextPreparer, prepare_passages

__all__ = [
    "PreparedPassage",
    "OcrEvalMetrics",
    "compute_cer",
    "compute_wer",
    "evaluate_ocr_batch",
    "MultimodalTextPreparer",
    "prepare_passages",
]
