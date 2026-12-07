# Task 5: Multi-Document Summarization, Reliability Assessment & Integration
**B.Tech Project (BTP)**: Indian-Context-Aware Multilingual & Multimodal Web Retrieval & Summarization

## Team Members
- **Meda Srinivas Teja** (Roll No: `230041022`)
- **Akshay** (Roll No: `230041039`)

---

## 40% Milestone Overview

This repository contains the first-phase deliverable (~40% milestone) for Task 5, fulfilling the guidelines specified in the project specification:
1. **Initial 1-Page Submission Document**: `task5_submission_writeup.md` (fully addresses the 7 required points on Page 7).
2. **Interface Schemas (`task5/schemas.py`)**: Defines standard data contracts connecting Tasks 1–4 to Task 5 (`EvidencePassage`, `ReliabilityReport`, `SummaryResult`).
3. **Evidence Selection & De-duplication (`task5/evidence_selector.py`)**: Filters redundant text and prevents a single source (such as low-credibility blogs) from dominating.
4. **Source-Grounded Summarizer (`task5/summarizer.py`)**: Multi-document summarization supporting Hindi/Devanagari and English with inline citations (`[S1]`, `[S2]`).
5. **Interpretable Reliability Engine (`task5/reliability_assessor.py`)**: Computes `HIGH`/`MEDIUM`/`LOW` reliability ratings accompanied by natural-language diagnostic explanations ("Why: ...").
6. **Unified Callable Pipeline (`task5/pipeline.py`)**: Implements `summarize_with_reliability(query, ranked_evidence)`.
7. **Verification & Benchmark Suite (`tests/`, `demo.py`)**: Reproduces the exact Rama query benchmark ($S1$–$S5$) from Page 6 and formatted output from Page 7.

---

## Work Breakdown

| Member | Focus Area | Code / Module |
|---|---|---|
| **Meda Srinivas Teja** (230041022) | **Interpretable Reliability Assessment & System Integration** | `reliability_assessor.py`, `pipeline.py`, factor weighting, contradiction detection, system tests |
| **Akshay** (230041039) | **Multi-Document Summarization & Evidence Diversity** | `evidence_selector.py`, `summarizer.py`, citation attribution, Devanagari text synthesis |

---

## Quickstart & Execution

### 1. Run the Interactive Demo
```bash
python demo.py
```

### 2. Run the Automated Tests
```bash
python -m unittest discover tests
```

---

## Benchmark Example (Rama Query)
The system reproduces the exact logic outlined on Pages 6 and 7 of the specification:
- Inputs: $S1$ (English academic), $S2$ (Indian scholarly), $S3$ (Scanned Sanskrit book, OCR 0.93), $S4$ (Temple board, OCR 0.89), $S5$ (Anonymous blog - downweighted).
- Output: Concise Devanagari multi-document summary with inline citations `[S2, S3]`, `[S1]`, `[S4]`.
- Reliability: `HIGH`.
- Reason: Multiple independent sources support the main points; strong India-context evidence; high OCR confidence; no unresolved contradictions.
