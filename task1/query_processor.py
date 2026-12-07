"""
Task 1: Script Detection, Spelling Normalization & Cross-Lingual Query Expansion
Handles Hindi (Devanagari), Roman Hindi, Hinglish (mixed), and English queries.
"""

import re
import unicodedata
from typing import Dict, List, Set, Tuple
from .schemas import QueryAnalysis, QueryScript


# Common Roman-Hindi function words and query terms
ROMAN_HINDI_LEXICON: Set[str] = {
    "kya", "kyu", "kyun", "kyo", "kaise", "kese", "kaun", "kon", "kab", "kahan",
    "kaha", "hain", "hai", "tha", "the", "thi", "hota", "hoti", "hote", "mante",
    "maante", "log", "aur", "mein", "me", "ko", "ki", "ka", "ke", "se", "par",
    "liye", "bhagwan", "bhagwaan", "ram", "raam", "shri", "dharma", "dharm",
    "itihas", "itihaas", "sabhyata", "lipi", "bharat", "bharatiya", "ved",
    "puran", "mandir", "granth", "ayurved", "ayurveda", "nalanda", "padha",
    "gaya", "ja", "sakta", "sakti", "chuka", "chuki", "kyon", "bare", "baare",
}

# Roman Hindi spelling normalization map (variants -> canonical form)
ROMAN_SPELLING_MAP: Dict[str, str] = {
    "kyu": "kyun",
    "kyo": "kyun",
    "kyon": "kyun",
    "kese": "kaise",
    "kon": "kaun",
    "kaha": "kahan",
    "raam": "ram",
    "rama": "ram",
    "bhagwaan": "bhagwan",
    "maante": "mante",
    "itihaas": "itihas",
    "baare": "bare",
    "dharm": "dharma",
    "ayurved": "ayurveda",
    "ramayan": "ramayana",
    "valmiki": "valmiki",
    "sindhu": "sindhu",
    "bhaarat": "bharat",
    "shree": "shri",
    "shilalekh": "shilalekh",
}

# Bidirectional cross-lingual concept bridge: canonical concept -> (devanagari_terms, english_terms)
CROSS_LINGUAL_BRIDGE: Dict[str, Tuple[List[str], List[str]]] = {
    "ram": (
        ["राम", "श्रीराम", "मर्यादा पुरुषोत्तम", "वाल्मीकि रामायण", "रामचरितमानस"],
        ["Rama", "Ramayana", "Maryada Purushottama", "Valmiki Ramayana", "divinity of Rama"],
    ),
    "bhagwan": (
        ["भगवान", "ईश्वरीय अवतार", "पूजा परंपरा"],
        ["god", "divine incarnation", "avatar", "worship tradition"],
    ),
    "indus": (
        ["सिंधु घाटी सभ्यता", "हड़प्पा लिपि", "भारतीय पुरातत्व सर्वेक्षण"],
        ["Indus Valley Civilization", "Harappan script", "Indus script decipherment", "ASI"],
    ),
    "upi": (
        ["यूपीआई", "यूनिफाइड पेमेंट्स इंटरफेस", "भारतीय रिजर्व बैंक", "एनपीसीआई"],
        ["UPI", "Unified Payments Interface", "NPCI", "Reserve Bank of India", "RBI", "IMPS"],
    ),
    "ayurveda": (
        ["आयुर्वेद", "चरक संहिता", "सुश्रुत संहिता", "त्रिदोष सिद्धांत"],
        ["Ayurveda", "Charaka Samhita", "Sushruta Samhita", "Tridosha", "Indian traditional medicine"],
    ),
    "nalanda": (
        ["नालंदा विश्वविद्यालय", "नालंदा महाविहार", "प्राचीन भारतीय शिक्षा"],
        ["Nalanda University", "Nalanda Mahavihara", "ancient Indian university", "UNESCO Nalanda"],
    ),
}

# Token-level Roman Hindi -> Devanagari & English glossaries for general queries
ROMAN_TO_DEVANAGARI: Dict[str, str] = {
    "ram": "राम",
    "shri": "श्री",
    "kaise": "कैसे",
    "the": "थे",
    "ko": "को",
    "kyun": "क्यों",
    "bhagwan": "भगवान",
    "mante": "मानते",
    "hain": "हैं",
    "hai": "है",
    "log": "लोग",
    "kya": "क्या",
    "sindhu": "सिंधु",
    "ghati": "घाटी",
    "sabhyata": "सभ्यता",
    "lipi": "लिपि",
    "bharat": "भारत",
    "ayurveda": "आयुर्वेद",
    "nalanda": "नालंदा",
    "vishwavidyalaya": "विश्वविद्यालय",
    "itihas": "इतिहास",
    "dharma": "धर्म",
    "ramayana": "रामायण",
    "mandir": "मंदिर",
    "padha": "पढ़ा",
    "chuka": "चुका",
    "ja": "जा",
    "aur": "और",
}

DEVANAGARI_TO_CONCEPT: Dict[str, str] = {
    "राम": "ram",
    "श्रीराम": "ram",
    "रामायण": "ram",
    "भगवान": "bhagwan",
    "सिंधु": "indus",
    "हड़प्पा": "indus",
    "लिपि": "indus",
    "यूपीआई": "upi",
    "आयुर्वेद": "ayurveda",
    "चरक": "ayurveda",
    "सुश्रुत": "ayurveda",
    "नालंदा": "nalanda",
}

ENGLISH_TO_CONCEPT: Dict[str, str] = {
    "ram": "ram",
    "rama": "ram",
    "ramayana": "ram",
    "bhagwan": "bhagwan",
    "indus": "indus",
    "harappan": "indus",
    "sindhu": "indus",
    "upi": "upi",
    "npci": "upi",
    "rbi": "upi",
    "ayurveda": "ayurveda",
    "charaka": "ayurveda",
    "sushruta": "ayurveda",
    "nalanda": "nalanda",
}

INDIAN_CONTEXT_SIGNALS: Set[str] = {
    "ram", "rama", "ramayana", "valmiki", "tulsidas", "bhagwan", "dharma",
    "sanskrit", "veda", "purana", "indus", "harappan", "sindhu", "asi",
    "india", "indian", "bharat", "upi", "npci", "rbi", "ayurveda", "charaka",
    "sushruta", "nalanda", "temple", "mandir", "shilalekh", "hindi", "devanagari",
    "राम", "रामायण", "भगवान", "सिंधु", "हड़प्पा", "भारत", "भारतीय", "आयुर्वेद",
    "नालंदा", "मंदिर", "पुराण", "संस्कृत", "यूपीआई",
}


class MultilingualQueryProcessor:
    """
    Task 1 processor performing:
    1. Script detection (Devanagari, Roman Hindi, English, Mixed)
    2. Unicode & Roman-Hindi spelling normalization
    3. Cross-lingual query expansion (Devanagari + English + domain synonyms)
    """

    DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
    LATIN_RE = re.compile(r"[A-Za-z]")
    ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")

    def normalize_text(self, text: str) -> str:
        """Applies Unicode NFC normalization, zero-width cleanup, and whitespace folding."""
        text = unicodedata.normalize("NFC", text or "")
        text = self.ZERO_WIDTH_RE.sub("", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def detect_script(self, text: str) -> QueryScript:
        """Detects whether the query is Devanagari, Roman Hindi, English, or Mixed."""
        dev_chars = len(self.DEVANAGARI_RE.findall(text))
        lat_chars = len(self.LATIN_RE.findall(text))

        if dev_chars > 0 and lat_chars == 0:
            return QueryScript.DEVANAGARI
        if dev_chars > 0 and lat_chars > 0:
            dev_ratio = dev_chars / max(1, dev_chars + lat_chars)
            if dev_ratio >= 0.70:
                return QueryScript.DEVANAGARI
            return QueryScript.MIXED

        # Pure Latin script: distinguish Roman Hindi vs English
        tokens = re.findall(r"[a-zA-Z]+", text.lower())
        if not tokens:
            return QueryScript.ENGLISH
        roman_hits = sum(1 for t in tokens if t in ROMAN_HINDI_LEXICON or t in ROMAN_SPELLING_MAP)
        if roman_hits >= 2 or (roman_hits / len(tokens)) >= 0.30:
            return QueryScript.ROMAN_HINDI
        return QueryScript.ENGLISH

    def normalize_roman_spelling(self, text: str) -> str:
        """Canonicalizes common Roman Hindi spelling variations."""
        def _replace(match: re.Match) -> str:
            tok = match.group(0)
            lower = tok.lower()
            return ROMAN_SPELLING_MAP.get(lower, tok)

        return re.sub(r"\b[A-Za-z]+\b", _replace, text)

    def _detect_concepts(self, normalized_text: str) -> List[str]:
        concepts: List[str] = []
        lower = normalized_text.lower()

        for dev_term, concept in DEVANAGARI_TO_CONCEPT.items():
            if dev_term in normalized_text and concept not in concepts:
                concepts.append(concept)

        tokens = re.findall(r"[a-zA-Z0-9]+", lower)
        for tok in tokens:
            canon = ROMAN_SPELLING_MAP.get(tok, tok)
            if canon in ENGLISH_TO_CONCEPT:
                c = ENGLISH_TO_CONCEPT[canon]
                if c not in concepts:
                    concepts.append(c)

        return concepts

    def _transliterate_roman_to_devanagari(self, text: str) -> str:
        """Word-level transliteration helper for Roman Hindi queries."""
        tokens = re.findall(r"[\w\u0900-\u097F]+", text)
        mapped = []
        for tok in tokens:
            if self.DEVANAGARI_RE.search(tok):
                mapped.append(tok)
            else:
                canon = ROMAN_SPELLING_MAP.get(tok.lower(), tok.lower())
                mapped.append(ROMAN_TO_DEVANAGARI.get(canon, tok))
        return " ".join(mapped)

    def process(self, raw_query: str) -> QueryAnalysis:
        """Runs full Task 1 analysis and cross-lingual expansion."""
        cleaned = self.normalize_text(raw_query)
        script = self.detect_script(cleaned)

        if script in (QueryScript.ROMAN_HINDI, QueryScript.MIXED):
            normalized = self.normalize_roman_spelling(cleaned)
        else:
            normalized = cleaned

        target_language = "hi" if script in (QueryScript.DEVANAGARI, QueryScript.ROMAN_HINDI, QueryScript.MIXED) else "en"
        concepts = self._detect_concepts(normalized)

        # Build Devanagari & English query forms
        dev_terms: List[str] = []
        en_terms: List[str] = []
        for c in concepts:
            d_list, e_list = CROSS_LINGUAL_BRIDGE.get(c, ([], []))
            dev_terms.extend(d_list)
            en_terms.extend(e_list)

        if script == QueryScript.DEVANAGARI:
            devanagari_query = normalized
        elif script in (QueryScript.ROMAN_HINDI, QueryScript.MIXED):
            devanagari_query = self._transliterate_roman_to_devanagari(normalized)
        else:
            devanagari_query = " ".join(dict.fromkeys(dev_terms[:4])) if dev_terms else normalized

        if script == QueryScript.ENGLISH:
            english_query = normalized
        else:
            english_query = " ".join(dict.fromkeys(en_terms[:5])) if en_terms else normalized

        # Build deduplicated cross-lingual expanded queries
        expanded: List[str] = [normalized]
        if devanagari_query and devanagari_query not in expanded:
            expanded.append(devanagari_query)
        if english_query and english_query not in expanded:
            expanded.append(english_query)
        if dev_terms:
            hi_exp = " ".join(dict.fromkeys(dev_terms[:5]))
            if hi_exp not in expanded:
                expanded.append(hi_exp)
        if en_terms:
            en_exp = " ".join(dict.fromkeys(en_terms[:5]))
            if en_exp not in expanded:
                expanded.append(en_exp)

        # Check Indian-context signal
        all_tokens = set(re.findall(r"[\w\u0900-\u097F]+", normalized.lower()))
        is_india = bool(concepts) or bool(all_tokens.intersection(INDIAN_CONTEXT_SIGNALS))

        return QueryAnalysis(
            raw_query=raw_query,
            normalized_query=normalized,
            script=script,
            target_language=target_language,
            devanagari_query=devanagari_query,
            english_query=english_query,
            expanded_queries=expanded,
            detected_entities=concepts,
            is_indian_context_query=is_india,
        )


def process_query(raw_query: str) -> QueryAnalysis:
    """Convenience entry point for Task 1."""
    return MultilingualQueryProcessor().process(raw_query)
