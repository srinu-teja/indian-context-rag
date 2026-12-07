# Initial Project Write-Up: Task 5
## Multi-Document Summarization, Reliability Assessment & End-to-End Integration

**Project Title**: Indian-Context-Aware Multilingual and Multimodal Web Retrieval & Summarization  
**Team Members**:
- **Meda Srinivas Teja** (Roll No: `230041022`)
- **Akshay** (Roll No: `230041039`)

---

### 1. Exact Sub-Problem Addressed
Given a user query (in Hindi, Roman Hindi, or English) and a set of dynamically retrieved, heterogeneous, ranked evidence passages from Tasks 1–4 (consisting of direct web text, OCR-extracted book/photograph text, academic articles, and institutional sources), Task 5 solves two intertwined sub-problems:
1. **Source-Grounded Multi-Document Summarization**: Generating a concise, coherent, and non-redundant synthesis answering the query in the user's preferred language (prioritizing Hindi/Devanagari for Hindi queries) with precise citations for all major claims.
2. **Interpretable Reliability Assessment & Integration**: Estimating and communicating how strongly the final synthesis is supported using an interpretable qualitative scale (`HIGH`, `MEDIUM`, `LOW`) accompanied by explicit reasoning ("Why: ...") derived from evidence provenance, source authority, OCR confidence, Indian-context relevance, cross-source agreement, and contradiction detection.

---

### 2. Input and Expected Output of the Module

- **Input**:
  - `query`: The normalized user query and language flag (e.g., Hindi, Roman Hindi, English).
  - `ranked_evidence`: A list of ranked passages containing:
    - `passage_id`: Unique identifier (e.g., $S1, S2, \dots$).
    - `text`: Clean textual content (from direct extraction or OCR).
    - `source_type`: Domain/format (academic, institutional, scanned manuscript, photograph, blog).
    - `query_rel`: Query-passage relevance score in $[0, 1]$ (from Task 4).
    - `india_rel`: Indian-context relevance score in $[0, 1]$ (from Task 4).
    - `source_signal`: Credibility weight (`High`, `Medium`, `Low`) based on provenance.
    - `ocr_conf`: OCR extraction confidence in $[0, 1]$ (null if direct text).
- **Output**:
  - `answer`: Multi-document concise summary in the target language with inline citation markers (e.g., `[S1]`, `[S2]`).
  - `cited_sources`: Metadata list of sources directly corroborating the answer.
  - `reliability`: Qualitative rating (`HIGH` | `MEDIUM` | `LOW`).
  - `explanation`: Human-interpretable diagnostic breakdown explaining the reliability score (source diversity, India-context strength, OCR reliability, and agreement/contradiction notes).

---

### 3. Proposed Workflow / Methodology

```
                    +------------------------------------+
                    | Ranked Evidence from Tasks 1, 3, 4 |
                    +------------------------------------+
                                      |
                                      v
              [Step 1: Evidence Filtering & Diversity (MMR)]
                    - Remove duplicate / near-duplicate passages
                    - Prevent single-source dominance via clustering
                                      |
                                      v
              [Step 2: Language-Aware Grounded Summarization]
                    - Adapt Open-MDS multi-document fusion
                    - Ground claims directly to evidence passages
                    - Produce Hindi/English response with inline citations
                                      |
                                      v
              [Step 3: Multi-Factor Interpretable Reliability Engine]
                    - Source Signal Weighting (Academic/Institutional vs Blog)
                    - Indian-Context Relevance Validation
                    - OCR Confidence Calibration (penalize low OCR confidence)
                    - Cross-Source Corroboration & Contradiction Detection
                                      |
                                      v
              [Step 4: Unified Response Generation & Diagnostics]
                    - Final Answer + Citations + Reliability Card
```

---

### 4. Existing Open-Source Models, Tools, and Papers to be Studied
1. **AllenAI Open-MDS** (`allenai/open-mds`): Framework for multi-document summarization, retrieval-augmented generation, and query-focused document fusion.
2. **Pre-trained Multilingual Generators**: IndicBART (AI4Bharat), mT5 (Google), mBART-50, and quantized instruction-tuned LLMs (e.g., Llama-3-8B-Instruct with Hindi/Devanagari prompting).
3. **Semantic Alignment & Cross-Encoders**: Multilingual Sentence-Transformers (`sentence-transformers/LaBSE`, `paraphrase-multilingual-mpnet-base-v2`) for cross-source claim agreement and NLI contradiction detection.
4. **Relevant Literature**: Multi-document summarization with attribution (Bohnet et al., 2022; Gao et al., 2023 "Attributed Text Generation"); Open-MDS benchmark (DeYoung et al., 2021).

---

### 5. Data or Test Cases Needed for Evaluation
1. **Benchmark Illustrative Query**: "राम कैसे थे? राम को क्यों भगवान मानते हैं लोग?" (Equivalent Roman Hindi: "Ram kaise the, Ram ko kyu Bhagwan mante hain log?").
2. **Heterogeneous Source Scenarios**:
   - $S1$: English academic perspective (high source signal, moderate Indian context).
   - $S2$: Indian scholarly Hindi source (high Indian context, high source signal).
   - $S3$: Scanned Sanskrit/Hindi book passage (high Indian context, high OCR confidence $0.93$).
   - $S4$: Temple inscription photograph (moderate query relevance, OCR confidence $0.89$, supplementary context only).
   - $S5$: Anonymous blog (high query relevance, low source credibility -> must not dominate).
3. **Stress Cases**:
   - Conflicting claims across sources (e.g., divergent historical dates or interpretations).
   - Degraded OCR confidence ($< 0.60$) to test penalty propagation.
   - Low Indian-context queries to ensure Indian context is not artificially forced.

---

### 6. Evaluation Metrics and Baseline

| Dimension | Evaluation Metric | Baseline Approach |
|---|---|---|
| **Coverage & Relevance** | ROUGE-1, ROUGE-2, ROUGE-L, multilingual BERTScore | Lead-3 / Centroid-based extractive multi-document summarizer |
| **Grounding & Attribution** | Citation precision & recall; claim verification score via NLI | Keyword / Lexical overlap matching between answer sentences and cited passages |
| **Reliability Calibration** | Agreement with human expert reliability assessments (Cohen's kappa) | Rule-based heuristic scoring engine aggregating source tier, context score, and OCR confidence |

---

### 7. Expected First-Phase Deliverable (40% Milestone) and Next Task Connection

- **Phase-1 Deliverables (40% Milestone)**:
  - Clean Python package `task5/` with standardized interfaces: `schemas.py`, `evidence_selector.py`, `summarizer.py`, and `reliability_assessor.py`.
  - Callable entry point `summarize_with_reliability(query, ranked_evidence)`.
  - Heuristic multi-factor reliability scoring engine producing `HIGH` / `MEDIUM` / `LOW` with natural-language justifications.
  - Reproducible verification test suite executing the Rama query benchmark.
- **Connection to Tasks 1–4**:
  - Directly consumes the output of **Task 4** (`rank_evidence`), incorporating OCR metadata from **Task 3**, retrieved documents from **Task 2**, and language intent from **Task 1**.
  - Provides the end-to-end user-facing API and CLI demonstrator for the entire collaborative project.

---

### Individual Responsibilities for the 40% Milestone
- **Meda Srinivas Teja** (230041022): Reliability assessment engine (`reliability_assessor.py`), factor weighting (OCR confidence calibration, source tier scoring, contradiction penalty), integration pipeline (`pipeline.py`), and test validation.
- **Akshay** (230041039): Evidence selection and redundancy reduction (`evidence_selector.py`), multilingual grounded summarization logic (`summarizer.py`), citation mapping, and test case structuring.
