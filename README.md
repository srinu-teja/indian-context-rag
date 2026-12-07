# Indian-Context Multilingual & Multimodal Retrieval & Summarization

An end-to-end **Indian-context-aware multilingual and multimodal retrieval, OCR, ranking, multi-document summarization, and interpretable reliability assessment** system (B.Tech Project, IIT Indore).

Supports queries in **Hindi (Devanagari)**, **Roman Hindi (Hinglish)**, and **English**, collecting webpages, PDFs, scanned manuscripts, and photographs with metadata provenance, processing English & Devanagari OCR with confidence scoring, ranking primary/scholarly Indian evidence with decoupled source reliability, and synthesizing cited answers paired with transparent `HIGH / MEDIUM / LOW` reliability justifications.

---

## End-to-End Architecture (Tasks 1–5)

```text
User Query (Hindi Devanagari / Roman Hindi / English)
        │
        ▼
[Task 1: task1/] Multilingual Query Understanding
        • Script detection (Devanagari / Roman Hindi / English / Mixed)
        • Unicode NFC & Roman-Hindi spelling normalization
        • Cross-lingual query expansion (Devanagari ↔ English ↔ Indic scholarly terms)
        │
        ▼
[Task 2: task2/] Dynamic Web & Multimodal Collection with Provenance
        • Heterogeneous collection: webpages, digital PDFs, scanned books, temple/inscription images
        • Domain authority & source-tier provenance tagging (gov.in, rbi.org.in, asi.nic.in, ac.in, archive.org, blogs)
        • Optional live Hindi & English Wikipedia REST retrieval (--live-web)
        │
        ▼
[Task 3: task3/] Multimodal Text Preparation & English/Devanagari OCR
        • Automatic scan detection (digital text vs scanned PDF/image)
        • Direct HTML/text parsing + pluggable English & Devanagari OCR (Tesseract / EasyOCR / calibrated fallback)
        • Unicode NFC cleanup, OCR confidence calibration & shingle-based near-duplicate removal
        • Corpus-level CER & WER evaluation harness (task3/metrics.py)
        │
        ▼
[Task 4: task4/] Indian-Context Evidence Ranking
        • Multilingual sentence embeddings (LaBSE / mMPNet or cross-lingual semantic fallback)
        • Indic script, cultural, and primary-text cues
        • Strictly DECOUPLES contextual relevance (query_rel, india_rel) from source reliability (source_signal)
        • IR evaluation metrics: Precision@K, Recall@K, and nDCG@K (task4/metrics.py)
        │
        ▼
[Task 5: task5/] Open-MDS Multi-Document Summarization & Interpretable Reliability
        • Diversity-constrained evidence selection + Autonomous OCR Uncertainty Routing
        • Parallel synthesis & reliability evaluation (Open-MDS grounded synthesis + Semantic Contradiction Agent)
        • Cited Hindi/English answer + HIGH / MEDIUM / LOW rating with diagnostic "Why:" breakdown
```

---

## Repository Structure

| Path | Task / Component | Description |
| --- | --- | --- |
| `task1/` | **Task 1 — Query Processing** | `query_processor.py`, `schemas.py` — Script detection, spelling normalization, cross-lingual expansion. |
| `task2/` | **Task 2 — Multimodal Retrieval** | `retriever.py`, `schemas.py` — Webpages, PDFs, scanned manuscripts & images with domain provenance. |
| `task3/` | **Task 3 — OCR & Preparation** | `ocr_and_prep.py`, `metrics.py`, `schemas.py` — Scan detection, EN/Devanagari OCR, dedup, **CER/WER**. |
| `task4/` | **Task 4 — Evidence Ranking** | `ranker.py`, `embedder.py`, `metrics.py` — Multilingual embeddings, Indic cues, **Precision@K / nDCG**. |
| `task5/` | **Task 5 — Summarization & Reliability** | `pipeline.py`, `evidence_selector.py`, `summarizer.py`, `reliability_assessor.py`, `agentic_llm.py` — Grounded cited synthesis & interpretable `HIGH/MEDIUM/LOW` reliability. |
| `pipeline_e2e.py` | **End-to-End Orchestrator & CLI** | Unified `IndianContextRAGPipeline` and `run_end_to_end(query)` connecting Tasks 1 → 5. |
| `evaluate_full_pipeline.py` | **Full Benchmark Harness** | Evaluates Task 1 script accuracy, Task 3 CER/WER & dedup, Task 4 Precision@3/nDCG@3, and Task 5 calibration. |
| `tests/` | **Automated Test Suite** | `test_full_pipeline.py` (Tasks 1–5 E2E) & `test_rama_example.py` (Task 5 benchmark). |
| `Task5_BTP_Multilingual_Summarization.ipynb` | **Colab / Jupyter Notebook** | Interactive demonstration & evaluation notebook. |

---

## Quickstart

### 1. Run the Full End-to-End Pipeline (Tasks 1 → 5)
```bash
# Run built-in multilingual showcase (Roman Hindi, Devanagari Hindi, and English)
python pipeline_e2e.py --demo

# Run any custom query
python pipeline_e2e.py --query "Ram kaise the, Ram ko kyu Bhagwan mante hain log?"

# Combine multimodal corpus with live Hindi & English Wikipedia retrieval
python pipeline_e2e.py --query "How does UPI work in India?" --live-web
```

### 2. Run Full Evaluation Metrics (CER/WER, Precision@K, nDCG, Reliability)
```bash
python evaluate_full_pipeline.py
```

### 3. Run All Unit & Integration Tests
```bash
python -m unittest discover tests -v
```

### 4. Optional: Enable Live Gemini LLM Agents, Transformer Embeddings & Local OCR
```bash
export GEMINI_API_KEY="your-api-key"
pip install google-generativeai sentence-transformers pytesseract Pillow
```
*(Without external packages or API keys, the pipeline automatically runs its deterministic cross-lingual embedder, calibrated OCR fallback, and Open-MDS extractive synthesis so all demos, benchmarks, and tests are 100% reproducible offline.)*

---

## Team
- **Meda Srinivas Teja** (`230041022`) — IIT Indore
- **Akshay** (`230041039`) — IIT Indore
