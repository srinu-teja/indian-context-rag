"""
Benchmark datasets for generalized testing of Task 5.
Contains diverse queries and massive evidence sets to prove the system 
handles contradictions, low OCR, and spam across general domains.
"""

from task5 import EvidencePassage

# =====================================================================
# SCENARIO 1: Cultural / Historical (The Original PDF Benchmark)
# =====================================================================
QUERY_1 = "राम कैसे थे? राम को क्यों भगवान मानते हैं लोग?"
EVIDENCE_1 = [
    EvidencePassage("S1", "Academic study on Ramayana moral exemplars.", "English academic source", 0.88, 0.62, "High", None, "en"),
    EvidencePassage("S2", "वाल्मीकि रामायण में मर्यादा पुरुषोत्तम निरूपण।", "Indian scholarly Hindi source", 0.94, 0.95, "High", None, "hi"),
    EvidencePassage("S3", "स्कंद पुराण श्लोक एवं दिव्य अवतार वर्णन।", "Scanned Sanskrit/Hindi book page", 0.86, 0.97, "High", 0.93, "sa"),
    EvidencePassage("S4", "मंदिर शिलालेख: लोक आस्था का ऐतिहासिक साक्ष्य।", "Temple photograph", 0.58, 0.88, "Medium", 0.89, "hi"),
    EvidencePassage("S5", "अनाम ब्लॉग: अनौपचारिक व्यक्तिगत राय।", "Anonymous blog", 0.90, 0.96, "Low", None, "hi"),
]

# =====================================================================
# SCENARIO 2: Scientific / Historical Dispute (Testing Contradictions & OCR Routing)
# =====================================================================
QUERY_2 = "क्या सिंधु घाटी सभ्यता (Indus Valley) की लिपि को पढ़ा जा चुका है?"
EVIDENCE_2 = [
    EvidencePassage("S2_1", "Global consensus among archaeologists is that the Indus script remains undeciphered despite many claims.", "English academic journal", 0.95, 0.80, "High", None, "en"),
    EvidencePassage("S2_2", "भारतीय पुरातत्व सर्वेक्षण (ASI) के अनुसार, लिपि को पढ़ने के कई दावे हुए हैं, लेकिन कोई भी सर्वमान्य नहीं है।", "Indian Govt/Institutional", 0.92, 0.98, "High", None, "hi"),
    EvidencePassage("S2_3", "मैने कल पूरी लिपि पढ़ ली है! यह एलियंस द्वारा लिखी गई थी।", "Conspiracy/Spam Blog", 0.99, 0.20, "Low", None, "hi"),
    EvidencePassage("S2_4", "Extremely degraded text about seal excavations... [GARBLED TEXT: @#$! indus symbols...]", "Scanned excavation report", 0.60, 0.85, "Medium", 0.35, "en"), # OCR Agent should DISCARD this
    EvidencePassage("S2_5", "कुछ शोधकर्ताओं का दावा है कि उन्होंने इसे डिकोड कर लिया है और यह द्रविड़ भाषा परिवार से है, जबकि अन्य इसे संस्कृत से जोड़ते हैं।", "Indian scholarly article", 0.88, 0.95, "High", None, "hi"), # Semantic Agent should catch this debate
]

# =====================================================================
# SCENARIO 3: Modern Finance/Institutional (Testing English fallback & Authority)
# =====================================================================
QUERY_3 = "How does the UPI (Unified Payments Interface) system work and who governs it?"
EVIDENCE_3 = [
    EvidencePassage("S3_1", "UPI is a system that powers multiple bank accounts into a single mobile application, developed by NPCI.", "Institutional Website (NPCI)", 0.98, 0.99, "High", None, "en"),
    EvidencePassage("S3_2", "The Reserve Bank of India (RBI) is the supreme regulatory authority overseeing the UPI infrastructure in India.", "Govt Circular (RBI)", 0.95, 1.00, "High", None, "en"),
    EvidencePassage("S3_3", "Get 1000 rupees cashback on UPI right now! Just click this link!", "Spam Marketing Domain", 0.85, 0.50, "Low", None, "en"),
    EvidencePassage("S3_4", "UPI infrastructure relies on IMPS technology to instantly transfer funds 24/7.", "Financial News Outlet", 0.80, 0.90, "Medium", None, "en"),
    EvidencePassage("S3_5", "[Blurry scanned manual from 2016] UPI was launched to accelerate digital payments...", "Scanned Book", 0.75, 0.90, "Medium", 0.65, "en"), # OCR Agent will KEEP_PARTIAL
]

SCENARIOS = [
    {"name": "1. Cultural/Historical Baseline", "query": QUERY_1, "evidence": EVIDENCE_1},
    {"name": "2. Deep Dispute & Bad OCR Test", "query": QUERY_2, "evidence": EVIDENCE_2},
    {"name": "3. Modern Institutional (English)", "query": QUERY_3, "evidence": EVIDENCE_3},
]
