"""Data schemas for Task 2: Multimodal Web & Document Collection."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional


class MediaType(str, Enum):
    WEBPAGE = "webpage"
    PDF_DIGITAL = "pdf_digital"
    PDF_SCANNED = "pdf_scanned"
    IMAGE = "image"


class SourceTier(str, Enum):
    ACADEMIC = "academic"
    INSTITUTIONAL = "institutional"
    SCHOLARLY = "scholarly"
    PRIMARY_MANUSCRIPT = "primary_manuscript"
    INSCRIPTION_PHOTO = "inscription_photo"
    NEWS = "news"
    BLOG = "blog"
    UNKNOWN = "unknown"


@dataclass
class RawDocument:
    """
    A retrieved heterogeneous document/artifact with full metadata provenance
    produced by Task 2 and consumed by Task 3 (OCR & Text Preparation).
    """

    doc_id: str
    title: str
    url: str
    domain: str
    media_type: MediaType
    source_type: str
    source_tier: SourceTier
    language: str  # 'hi', 'en', 'sa', 'mixed'
    raw_content: str  # HTML, direct text, or scanned/image OCR payload
    is_scanned: bool = False
    ocr_ground_truth_conf: Optional[float] = None  # Known sensor/scan quality if pre-scanned
    retrieved_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    retrieval_query: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
