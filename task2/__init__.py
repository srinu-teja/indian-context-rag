"""
Task 2: Dynamic Multilingual & Multimodal Web Retrieval with Metadata Provenance
Collects webpages, PDFs, scanned books, and photographs with structured provenance.
"""

from .schemas import MediaType, SourceTier, RawDocument
from .retriever import MultimodalWebRetriever, retrieve_documents, classify_domain_provenance

__all__ = [
    "MediaType",
    "SourceTier",
    "RawDocument",
    "MultimodalWebRetriever",
    "retrieve_documents",
    "classify_domain_provenance",
]
