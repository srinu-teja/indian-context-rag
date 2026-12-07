"""
Task 3 Evaluation Metrics: Character Error Rate (CER) and Word Error Rate (WER)
Supports both English and Devanagari Unicode scripts with NFC normalization.
"""

import re
import unicodedata
from typing import List, Sequence, Tuple
from .schemas import OcrEvalMetrics


def _levenshtein_distance(seq_a: Sequence, seq_b: Sequence) -> int:
    """Computes standard Levenshtein edit distance using O(min(m, n)) memory."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev_row = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr_row = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr_row.append(
                min(
                    prev_row[j] + 1,      # deletion
                    curr_row[j - 1] + 1,  # insertion
                    prev_row[j - 1] + cost,  # substitution
                )
            )
        prev_row = curr_row
    return prev_row[-1]


def _normalize_eval_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_cer(reference: str, hypothesis: str) -> float:
    """Computes Character Error Rate (CER) = edit_distance(chars) / len(ref_chars)."""
    ref = _normalize_eval_text(reference)
    hyp = _normalize_eval_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    edits = _levenshtein_distance(list(ref), list(hyp))
    return edits / len(ref)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Computes Word Error Rate (WER) = edit_distance(words) / len(ref_words)."""
    ref_words = _normalize_eval_text(reference).split()
    hyp_words = _normalize_eval_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    edits = _levenshtein_distance(ref_words, hyp_words)
    return edits / len(ref_words)


def evaluate_ocr_batch(pairs: List[Tuple[str, str]]) -> OcrEvalMetrics:
    """
    Evaluates corpus-level micro-averaged CER and WER across (reference, hypothesis) pairs.
    """
    total_char_edits = 0
    total_ref_chars = 0
    total_word_edits = 0
    total_ref_words = 0

    for ref_raw, hyp_raw in pairs:
        ref = _normalize_eval_text(ref_raw)
        hyp = _normalize_eval_text(hyp_raw)
        total_char_edits += _levenshtein_distance(list(ref), list(hyp))
        total_ref_chars += len(ref)
        ref_w = ref.split()
        hyp_w = hyp.split()
        total_word_edits += _levenshtein_distance(ref_w, hyp_w)
        total_ref_words += len(ref_w)

    cer = total_char_edits / max(1, total_ref_chars)
    wer = total_word_edits / max(1, total_ref_words)
    return OcrEvalMetrics(
        cer=round(cer, 4),
        wer=round(wer, 4),
        total_ref_chars=total_ref_chars,
        total_ref_words=total_ref_words,
        total_char_edits=total_char_edits,
        total_word_edits=total_word_edits,
        num_samples=len(pairs),
    )
