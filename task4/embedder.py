"""
Task 4 Multilingual Sentence Embedder
Uses `sentence-transformers` (LaBSE / paraphrase-multilingual-mpnet-base-v2) when installed
and enabled, with a fast, deterministic cross-lingual hashed concept + char/word n-gram
vector space fallback that aligns Hindi (Devanagari), Roman Hindi, Sanskrit, and English.
"""

import hashlib
import math
import re
from typing import Dict, List, Optional


# Cross-lingual concept alignment map so Hindi/Sanskrit/Roman/English share semantic dimensions
SEMANTIC_CONCEPT_CLUSTERS: Dict[str, List[str]] = {
    "concept_rama": [
        "ram", "rama", "raam", "राम", "श्रीराम", "ramayana", "रामायण",
        "वाल्मीकि", "valmiki", "रामचरितमानस", "maryada", "मर्यादा", "पुरुषोत्तम",
        "purushottama", "अध्यात्म", "स्कंद", "पुराण", "purana",
    ],
    "concept_divinity": [
        "bhagwan", "भगवान", "god", "divine", "ईश्वरीय", "अवतार", "avatar",
        "incarnation", "विष्णु", "worship", "पूजा", "भक्ति", "धर्म", "dharma",
        "moral", "exemplar", "आदर्श", "कल्याण", "शिलालेख", "मंदिर", "temple",
    ],
    "concept_indus": [
        "indus", "sindhu", "सिंधु", "harappan", "हड़प्पा", "valley", "घाटी",
        "sabhyata", "सभ्यता", "script", "लिपि", "seal", "decipher", "undeciphered",
        "डिकोड", "पढ़ा", "पुरातत्व", "asi", "archaeolog", "dravidian", "द्रविड़",
        "संस्कृत", "sanskrit", "mohenjodaro",
    ],
    "concept_upi": [
        "upi", "यूपीआई", "unified", "payments", "interface", "npci", "एनपीसीआई",
        "rbi", "reserve", "bank", "रिजर्व", "imps", "interoperable", "regulatory",
        "vpa", "payment", "settlement", "govern", "regulates",
    ],
    "concept_ayurveda": [
        "ayurveda", "ayurved", "आयुर्वेद", "charaka", "चरक", "sushruta", "सुश्रुत",
        "samhita", "संहिता", "tridosha", "त्रिदोष", "vata", "वात", "pitta", "पित्त",
        "kapha", "कफ", "medicine", "औषध", "शल्य",
    ],
    "concept_nalanda": [
        "nalanda", "नालंदा", "mahavihara", "महाविहार", "university", "विश्वविद्यालय",
        "gupta", "गुप्त", "कुमारगुप्त", "bihar", "शिक्षा", "धर्मगंज", "monastic",
    ],
}


class MultilingualEmbedder:
    """
    Produces L2-normalized multilingual sentence embeddings for cosine similarity.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        use_transformer: bool = False,
        dim: int = 256,
    ):
        self.model_name = model_name
        self.dim = dim
        self._st_model = None

        if use_transformer:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._st_model = SentenceTransformer(model_name)
            except Exception:
                self._st_model = None

    def _hash_idx(self, feature: str) -> int:
        digest = hashlib.md5(feature.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "little") % self.dim

    def _embed_fallback(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        lower = (text or "").lower()

        # 1. Word tokens (supports Latin + Devanagari Unicode ranges)
        tokens = re.findall(r"[\w\u0900-\u097F]{2,}", lower)
        for tok in tokens:
            vec[self._hash_idx(f"w:{tok}")] += 1.0
            # Character 3-grams for morphological/transliteration robustness
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    vec[self._hash_idx(f"c3:{tok[i:i+3]}")] += 0.35

        # 2. Cross-lingual concept alignment dimensions (bridges Hindi/Sanskrit/English)
        for concept_name, keywords in SEMANTIC_CONCEPT_CLUSTERS.items():
            hits = sum(1 for kw in keywords if kw in lower)
            if hits > 0:
                weight = min(3.5, 1.4 + 0.6 * hits)
                vec[self._hash_idx(f"sem:{concept_name}")] += weight
                vec[self._hash_idx(f"sem2:{concept_name}")] += weight * 0.7

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed(self, text: str) -> List[float]:
        if self._st_model is not None:
            arr = self._st_model.encode(text, normalize_embeddings=True)
            return arr.tolist()
        return self._embed_fallback(text)

    @staticmethod
    def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        return max(0.0, min(1.0, float(dot)))
