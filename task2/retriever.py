"""
Task 2: On-the-Fly Multilingual Web & Multimodal Document Collector
Supports:
- Live Wikipedia/Web retrieval (English & Hindi) via stdlib urllib when `live_web=True`
- Domain provenance & authority tier classification
- Multimodal Indian-context corpus (webpages, digital PDFs, scanned manuscripts,
  temple inscription images, government circulars, academic papers, and blogs)
  for reproducible offline execution & benchmarking.
"""

import json
import re
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple
from task1.schemas import QueryAnalysis
from .schemas import MediaType, RawDocument, SourceTier


# Domain provenance rules -> (SourceTier, source_type_label, credibility_hint)
DOMAIN_PROVENANCE_RULES: List[Tuple[str, SourceTier, str]] = [
    ("gov.in", SourceTier.INSTITUTIONAL, "Indian Government / Institutional Portal"),
    ("nic.in", SourceTier.INSTITUTIONAL, "Indian Government / Institutional Portal"),
    ("rbi.org.in", SourceTier.INSTITUTIONAL, "Reserve Bank of India Circular"),
    ("npci.org.in", SourceTier.INSTITUTIONAL, "NPCI Institutional Specification"),
    ("asi.nic.in", SourceTier.INSTITUTIONAL, "Archaeological Survey of India"),
    ("ac.in", SourceTier.ACADEMIC, "Indian Academic Institution"),
    (".edu", SourceTier.ACADEMIC, "Academic Research Publication"),
    ("jstor.org", SourceTier.ACADEMIC, "Peer-Reviewed Academic Journal"),
    ("doi.org", SourceTier.ACADEMIC, "Peer-Reviewed Academic Journal"),
    ("sanskritdocuments.org", SourceTier.PRIMARY_MANUSCRIPT, "Indian Scholarly Primary Text"),
    ("archive.org", SourceTier.PRIMARY_MANUSCRIPT, "Scanned Archival Manuscript/Book"),
    ("wikipedia.org", SourceTier.SCHOLARLY, "Encyclopedic Reference"),
    ("thehindu.com", SourceTier.NEWS, "National News Publication"),
    ("indianexpress.com", SourceTier.NEWS, "National News Publication"),
    ("blogspot.com", SourceTier.BLOG, "Anonymous / Personal Blog"),
    ("wordpress.com", SourceTier.BLOG, "Personal Blog"),
    ("medium.com", SourceTier.BLOG, "User-Contributed Blog"),
]


def classify_domain_provenance(url: str) -> Tuple[str, SourceTier, str]:
    """Extracts domain and classifies provenance tier from a URL."""
    parsed = urllib.parse.urlparse(url)
    domain = (parsed.netloc or url).lower().lstrip("www.")
    for suffix, tier, label in DOMAIN_PROVENANCE_RULES:
        if suffix in domain:
            return domain, tier, label
    return domain, SourceTier.UNKNOWN, "General Web Source"


def _build_multimodal_corpus() -> Dict[str, List[Dict]]:
    """
    Heterogeneous multimodal corpus spanning webpages, digital PDFs,
    scanned manuscripts, temple photographs, and low-credibility blogs
    (including intentional near-duplicates to exercise Task 3 deduplication).
    """
    return {
        "ram": [
            {
                "doc_id": "S1",
                "title": "Rama as Moral Exemplar in Sanskrit Epic Literature",
                "url": "https://journals.oxford.edu/ramayana-moral-exemplar",
                "media_type": MediaType.PDF_DIGITAL,
                "source_type": "English academic source",
                "source_tier": SourceTier.ACADEMIC,
                "language": "en",
                "is_scanned": False,
                "raw_content": (
                    "Academic study of the Ramayana examining Rama's role as a moral exemplar "
                    "in Sanskrit epic literature, dharma ethics, and comparative religious traditions."
                ),
            },
            {
                "doc_id": "S2",
                "title": "वाल्मीकि रामायण और रामचरितमानस में मर्यादा पुरुषोत्तम श्रीराम",
                "url": "https://bhu.ac.in/sanskrit/valmiki-ramayana-maryada-purushottam",
                "media_type": MediaType.WEBPAGE,
                "source_type": "Indian scholarly Hindi source",
                "source_tier": SourceTier.SCHOLARLY,
                "language": "hi",
                "is_scanned": False,
                "raw_content": (
                    "<article><h1>मर्यादा पुरुषोत्तम श्रीराम</h1>"
                    "<p>वाल्मीकि रामायण और रामचरितमानस में राम को मर्यादा पुरुषोत्तम और धर्म के "
                    "साक्षात विग्रह के रूप में निरूपित किया गया है। सत्य, कर्तव्यपालन और प्रजा-कल्याण "
                    "के आदर्शों के कारण भारतीय परंपरा में उन्हें भगवान विष्णु के अवतार के रूप में पूजा जाता है।</p></article>"
                ),
            },
            {
                "doc_id": "S2_dup",
                "title": "मर्यादा पुरुषोत्तम श्रीराम (Mirror)",
                "url": "https://mirror.example.org/ramayana-maryada",
                "media_type": MediaType.WEBPAGE,
                "source_type": "Web mirror",
                "source_tier": SourceTier.UNKNOWN,
                "language": "hi",
                "is_scanned": False,
                "raw_content": (
                    "वाल्मीकि रामायण और रामचरितमानस में राम को मर्यादा पुरुषोत्तम और धर्म के "
                    "साक्षात विग्रह के रूप में निरूपित किया गया है। सत्य, कर्तव्यपालन और प्रजा-कल्याण "
                    "के आदर्शों के कारण भारतीय परंपरा में उन्हें भगवान विष्णु के अवतार के रूप में पूजा जाता है।"
                ),
            },
            {
                "doc_id": "S3",
                "title": "Skanda Purana & Adhyatma Ramayana Archival Scan",
                "url": "https://archive.org/details/skanda-purana-adhyatma-ramayana-scan",
                "media_type": MediaType.PDF_SCANNED,
                "source_type": "Scanned Sanskrit/Hindi book page",
                "source_tier": SourceTier.PRIMARY_MANUSCRIPT,
                "language": "sa",
                "is_scanned": True,
                "ocr_ground_truth_conf": 0.93,
                "raw_content": (
                    "स्कंद पुराण एवं अध्यात्म रामायण के श्लोकों में श्रीराम के ईश्वरीय अवतार और "
                    "जन-कल्याणकारी स्वरूप का विस्तृत वर्णन मिलता है।"
                ),
            },
            {
                "doc_id": "S4",
                "title": "Ayodhya Temple Devanagari Inscription Photograph",
                "url": "https://asi.nic.in/epigraphy/temple-board-ram-inscription.jpg",
                "media_type": MediaType.IMAGE,
                "source_type": "Temple photograph with Devanagari board",
                "source_tier": SourceTier.INSCRIPTION_PHOTO,
                "language": "hi",
                "is_scanned": True,
                "ocr_ground_truth_conf": 0.89,
                "raw_content": (
                    "मंदिर के प्रांगण में स्थापित प्राचीन शिलालेख पर उत्कीर्ण राम-नाम महिमा, "
                    "सदियों से चली आ रही भक्ति एवं पूजा परंपरा का अभिलेखीय साक्ष्य।"
                ),
            },
            {
                "doc_id": "S5",
                "title": "Ram ke baare mein mera personal blog",
                "url": "https://randomthoughts123.blogspot.com/ram-bhagwan-blog",
                "media_type": MediaType.WEBPAGE,
                "source_type": "Anonymous high-overlap blog",
                "source_tier": SourceTier.BLOG,
                "language": "hi",
                "is_scanned": False,
                "raw_content": (
                    "राम कैसे थे और राम को भगवान क्यों मानते हैं लोग — इस पर मेरे अनौपचारिक "
                    "व्यक्तिगत विचार और ब्लॉग पोस्ट बिना किसी ऐतिहासिक या शास्त्रीय संदर्भ के।"
                ),
            },
        ],
        "indus": [
            {
                "doc_id": "I1",
                "title": "Status of Indus Script Decipherment Research",
                "url": "https://jstor.org/stable/indus-script-consensus",
                "media_type": MediaType.PDF_DIGITAL,
                "source_type": "English academic journal",
                "source_tier": SourceTier.ACADEMIC,
                "language": "en",
                "is_scanned": False,
                "raw_content": (
                    "Global consensus among archaeologists and epigraphists is that the Indus Valley "
                    "(Harappan) script remains undeciphered due to short seal inscriptions and lack of a bilingual text."
                ),
            },
            {
                "doc_id": "I2",
                "title": "सिंधु घाटी सभ्यता की लिपि — भारतीय पुरातत्व सर्वेक्षण (ASI)",
                "url": "https://asi.nic.in/harappan-script-overview",
                "media_type": MediaType.WEBPAGE,
                "source_type": "Indian Govt/Institutional",
                "source_tier": SourceTier.INSTITUTIONAL,
                "language": "hi",
                "is_scanned": False,
                "raw_content": (
                    "भारतीय पुरातत्व सर्वेक्षण (ASI) के अनुसार सिंधु घाटी सभ्यता की लिपि को पढ़ने के "
                    "कई दावे किए गए हैं, लेकिन अभी तक कोई भी पाठन सर्वमान्य नहीं हुआ है।"
                ),
            },
            {
                "doc_id": "I3",
                "title": "Indus Seal Excavation Report (1931 Scan)",
                "url": "https://archive.org/details/mohenjodaro-seals-1931-degraded.pdf",
                "media_type": MediaType.PDF_SCANNED,
                "source_type": "Scanned excavation report",
                "source_tier": SourceTier.PRIMARY_MANUSCRIPT,
                "language": "en",
                "is_scanned": True,
                "ocr_ground_truth_conf": 0.38,
                "raw_content": (
                    "Extremely degraded scan... @#$! indus seal ###\ufffd symbols unreadable %%% broken glyphs."
                ),
            },
            {
                "doc_id": "I4",
                "title": "सिंधु लिपि पर भाषाई बहस — द्रविड़ बनाम संस्कृत मत",
                "url": "https://iiti.ac.in/history/indus-script-linguistic-debate",
                "media_type": MediaType.PDF_DIGITAL,
                "source_type": "Indian scholarly article",
                "source_tier": SourceTier.SCHOLARLY,
                "language": "hi",
                "is_scanned": False,
                "raw_content": (
                    "कुछ शोधकर्ताओं का दावा है कि उन्होंने सिंधु लिपि को डिकोड कर लिया है और यह "
                    "द्रविड़ भाषा परिवार से संबंधित है, जबकि अन्य विद्वान इसे प्रारंभिक संस्कृत से जोड़ते हैं।"
                ),
            },
            {
                "doc_id": "I5",
                "title": "मैंने सिंधु लिपि पढ़ ली — एलियन थ्योरी ब्लॉग",
                "url": "https://conspiracy-claims.blogspot.com/indus-aliens",
                "media_type": MediaType.WEBPAGE,
                "source_type": "Anonymous conspiracy blog",
                "source_tier": SourceTier.BLOG,
                "language": "hi",
                "is_scanned": False,
                "raw_content": (
                    "मैने कल पूरी सिंधु लिपि पढ़ ली है! यह एलियंस द्वारा लिखी गई थी और कोई सबूत नहीं चाहिए।"
                ),
            },
        ],
        "upi": [
            {
                "doc_id": "U1",
                "title": "Unified Payments Interface (UPI) Product Overview",
                "url": "https://npci.org.in/what-we-do/upi/product-overview",
                "media_type": MediaType.WEBPAGE,
                "source_type": "Institutional Website (NPCI)",
                "source_tier": SourceTier.INSTITUTIONAL,
                "language": "en",
                "is_scanned": False,
                "raw_content": (
                    "Unified Payments Interface (UPI) is an instant real-time payment system developed by "
                    "NPCI that powers multiple bank accounts into a single mobile application built over IMPS."
                ),
            },
            {
                "doc_id": "U2",
                "title": "RBI Regulatory Framework for Retail Payment Systems",
                "url": "https://rbi.org.in/scripts/upi-regulatory-circular.pdf",
                "media_type": MediaType.PDF_DIGITAL,
                "source_type": "Govt Circular (RBI)",
                "source_tier": SourceTier.INSTITUTIONAL,
                "language": "en",
                "is_scanned": False,
                "raw_content": (
                    "The Reserve Bank of India (RBI) regulates and supervises UPI under the Payment and "
                    "Settlement Systems Act, 2007, ensuring 24x7 interoperability and security compliance."
                ),
            },
            {
                "doc_id": "U3",
                "title": "UPI 2016 Launch Archival Handbook Scan",
                "url": "https://archive.org/details/npci-upi-handbook-2016.pdf",
                "media_type": MediaType.PDF_SCANNED,
                "source_type": "Scanned institutional handbook",
                "source_tier": SourceTier.PRIMARY_MANUSCRIPT,
                "language": "en",
                "is_scanned": True,
                "ocr_ground_truth_conf": 0.91,
                "raw_content": (
                    "UPI was launched in April 2016 by NPCI under RBI guidance to enable instant "
                    "inter-bank peer-to-peer and merchant transfers using Virtual Payment Addresses (VPA)."
                ),
            },
            {
                "doc_id": "U4",
                "title": "Get Free 1000 Cashback on UPI Now!",
                "url": "https://promo-cashback-deals.blogspot.com/upi-free",
                "media_type": MediaType.WEBPAGE,
                "source_type": "Spam marketing blog",
                "source_tier": SourceTier.BLOG,
                "language": "en",
                "is_scanned": False,
                "raw_content": (
                    "Get 1000 rupees free cashback on UPI right now! Click this promotional link!"
                ),
            },
        ],
        "ayurveda": [
            {
                "doc_id": "A1",
                "title": "Charaka Samhita and the Tridosha Theory of Ayurveda",
                "url": "https://ayush.gov.in/ayurveda-charaka-samhita-overview",
                "media_type": MediaType.WEBPAGE,
                "source_type": "Indian Govt/Institutional (Ministry of AYUSH)",
                "source_tier": SourceTier.INSTITUTIONAL,
                "language": "en",
                "is_scanned": False,
                "raw_content": (
                    "Ayurveda is a classical Indian medical system rooted in foundational Sanskrit treatises "
                    "including Charaka Samhita and Sushruta Samhita, centered on balancing Vata, Pitta, and Kapha (Tridosha)."
                ),
            },
            {
                "doc_id": "A2",
                "title": "चरक संहिता एवं सुश्रुत संहिता — स्कैन पांडुलिपि",
                "url": "https://archive.org/details/charaka-samhita-devanagari-scan.pdf",
                "media_type": MediaType.PDF_SCANNED,
                "source_type": "Scanned Sanskrit/Hindi manuscript",
                "source_tier": SourceTier.PRIMARY_MANUSCRIPT,
                "language": "hi",
                "is_scanned": True,
                "ocr_ground_truth_conf": 0.92,
                "raw_content": (
                    "चरक संहिता और सुश्रुत संहिता आयुर्वेद के प्रमुख शास्त्रीय ग्रंथ हैं, जिनमें त्रिदोष "
                    "(वात, पित्त, कफ), औषध विज्ञान तथा शल्य चिकित्सा का विस्तृत विवेचन है।"
                ),
            },
            {
                "doc_id": "A4",
                "title": "Historical & Clinical Perspectives on Ayurvedic Samhitas",
                "url": "https://bhu.ac.in/ims/ayurveda-charaka-tridosha-study",
                "media_type": MediaType.PDF_DIGITAL,
                "source_type": "Indian academic research paper",
                "source_tier": SourceTier.ACADEMIC,
                "language": "en",
                "is_scanned": False,
                "raw_content": (
                    "Scholarly analysis from Banaras Hindu University tracing diagnostic principles in "
                    "Charaka Samhita and Sushruta Samhita and their systematic classification of Tridosha physiology."
                ),
            },
            {
                "doc_id": "A3",
                "title": "Miracle Herbal Cure Blog",
                "url": "https://miracle-health-tips.blogspot.com/ayurveda-cure",
                "media_type": MediaType.WEBPAGE,
                "source_type": "Unverified health blog",
                "source_tier": SourceTier.BLOG,
                "language": "en",
                "is_scanned": False,
                "raw_content": "Drink this secret Ayurvedic tea to cure every illness overnight with zero evidence!",
            },
        ],
        "nalanda": [
            {
                "doc_id": "N1",
                "title": "Excavated Remains of Nalanda Mahavihara",
                "url": "https://asi.nic.in/world-heritage/nalanda-mahavihara",
                "media_type": MediaType.WEBPAGE,
                "source_type": "Indian Govt/Institutional (ASI)",
                "source_tier": SourceTier.INSTITUTIONAL,
                "language": "en",
                "is_scanned": False,
                "raw_content": (
                    "Nalanda Mahavihara in Bihar, founded in the 5th century CE under the Gupta Empire, "
                    "was an ancient residential monastic university attracting scholars across Asia for 800 years."
                ),
            },
            {
                "doc_id": "N2",
                "title": "नालंदा विश्वविद्यालय — प्राचीन भारतीय शिक्षा केंद्र",
                "url": "https://archive.org/details/nalanda-itihas-hindi-scan.pdf",
                "media_type": MediaType.PDF_SCANNED,
                "source_type": "Scanned Hindi historical book",
                "source_tier": SourceTier.PRIMARY_MANUSCRIPT,
                "language": "hi",
                "is_scanned": True,
                "ocr_ground_truth_conf": 0.91,
                "raw_content": (
                    "पाँचवीं शताब्दी में गुप्त शासक कुमारगुप्त प्रथम द्वारा स्थापित नालंदा महाविहार "
                    "प्राचीन भारत का विश्व-प्रसिद्ध आवासीय विश्वविद्यालय था, जहाँ धर्मगंज पुस्तकालय स्थित था।"
                ),
            },
        ],
    }


class MultimodalWebRetriever:
    """
    Task 2 Retriever: Collects webpages, digital PDFs, scanned documents, and images
    with full metadata provenance. Can combine live Hindi/English Wikipedia web search
    with the multimodal Indian-context corpus.
    """

    def __init__(self, live_web: bool = False, timeout: float = 5.0):
        self.live_web = live_web
        self.timeout = timeout
        self._corpus = _build_multimodal_corpus()

    def _fetch_wikipedia_live(self, query: str, lang: str = "en", limit: int = 2) -> List[RawDocument]:
        """Optional live web retrieval from Wikipedia OpenSearch + Summary REST API."""
        docs: List[RawDocument] = []
        encoded = urllib.parse.quote(query)
        search_url = (
            f"https://{lang}.wikipedia.org/w/api.php"
            f"?action=opensearch&search={encoded}&limit={limit}&namespace=0&format=json"
        )
        req = urllib.request.Request(
            search_url,
            headers={"User-Agent": "IndianContextRAG-BTP/1.0 (IIT Indore Academic Project)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            titles = data[1] if len(data) > 1 else []
            urls = data[3] if len(data) > 3 else []
            for idx, (title, url) in enumerate(zip(titles, urls)):
                sum_url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title)}"
                sreq = urllib.request.Request(
                    sum_url,
                    headers={"User-Agent": "IndianContextRAG-BTP/1.0 (IIT Indore Academic Project)"},
                )
                with urllib.request.urlopen(sreq, timeout=self.timeout) as sresp:
                    sdata = json.loads(sresp.read().decode("utf-8", errors="replace"))
                extract = sdata.get("extract", "").strip()
                if not extract:
                    continue
                domain, tier, stype = classify_domain_provenance(url)
                docs.append(
                    RawDocument(
                        doc_id=f"WEB_{lang.upper()}_{idx+1}",
                        title=title,
                        url=url,
                        domain=domain,
                        media_type=MediaType.WEBPAGE,
                        source_type=f"{lang.upper()} {stype}",
                        source_tier=tier,
                        language=lang,
                        raw_content=extract,
                        is_scanned=False,
                        retrieval_query=query,
                        metadata={"retrieval_mode": "live_web", "wiki_lang": lang},
                    )
                )
        except Exception:
            # Gracefully degrade if offline or blocked
            return []
        return docs

    def _score_corpus_match(self, entry: Dict, expanded_queries: List[str]) -> float:
        haystack = f"{entry['title']} {entry['raw_content']}".lower()
        q_tokens = set()
        for q in expanded_queries:
            q_tokens.update(re.findall(r"[\w\u0900-\u097F]{2,}", q.lower()))
        if not q_tokens:
            return 0.0
        hits = sum(1 for tok in q_tokens if tok in haystack)
        return hits / len(q_tokens)

    def retrieve(self, query_analysis: QueryAnalysis, max_docs: int = 10) -> List[RawDocument]:
        """Collects heterogeneous multilingual/multimodal documents with provenance."""
        collected: List[RawDocument] = []
        seen_ids = set()

        # 1. Concept-matched multimodal collection (webpages, PDFs, scans, images)
        matched_concepts = list(query_analysis.detected_entities)
        if "bhagwan" in matched_concepts and "ram" in matched_concepts:
            matched_concepts = [c for c in matched_concepts if c != "bhagwan"]

        candidate_entries: List[Tuple[float, Dict]] = []
        if matched_concepts:
            for concept in matched_concepts:
                for entry in self._corpus.get(concept, []):
                    candidate_entries.append((1.0, entry))
        else:
            # Lexical scan across full corpus
            for entries in self._corpus.values():
                for entry in entries:
                    score = self._score_corpus_match(entry, query_analysis.expanded_queries)
                    if score > 0.08:
                        candidate_entries.append((score, entry))
            candidate_entries.sort(key=lambda x: x[0], reverse=True)

        for _, entry in candidate_entries:
            if entry["doc_id"] in seen_ids:
                continue
            seen_ids.add(entry["doc_id"])
            domain, _, _ = classify_domain_provenance(entry["url"])
            collected.append(
                RawDocument(
                    doc_id=entry["doc_id"],
                    title=entry["title"],
                    url=entry["url"],
                    domain=domain,
                    media_type=entry["media_type"],
                    source_type=entry["source_type"],
                    source_tier=entry["source_tier"],
                    language=entry["language"],
                    raw_content=entry["raw_content"],
                    is_scanned=entry.get("is_scanned", False),
                    ocr_ground_truth_conf=entry.get("ocr_ground_truth_conf"),
                    retrieval_query=query_analysis.normalized_query,
                    metadata={
                        "retrieval_mode": "multimodal_corpus",
                        "media_type": entry["media_type"].value,
                    },
                )
            )

        # 2. Optional live multilingual web retrieval (English + Hindi Wikipedia)
        if self.live_web:
            if query_analysis.english_query:
                collected.extend(self._fetch_wikipedia_live(query_analysis.english_query, lang="en", limit=2))
            if query_analysis.devanagari_query:
                collected.extend(self._fetch_wikipedia_live(query_analysis.devanagari_query, lang="hi", limit=2))

        return collected[:max_docs]


def retrieve_documents(
    query_analysis: QueryAnalysis, live_web: bool = False, max_docs: int = 10
) -> List[RawDocument]:
    """Convenience entry point for Task 2."""
    return MultimodalWebRetriever(live_web=live_web).retrieve(query_analysis, max_docs=max_docs)
