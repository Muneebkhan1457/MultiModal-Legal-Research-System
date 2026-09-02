# Multimodal RAG System for Pakistani Legal Research — Complete Project Description (Bilingual Urdu + English Edition)

**Submitted by:** Muneeb Khan
**Program:** Data Science & AI — SMIT
**Bootcamp:** Data + AI Avengers
**Mentor:** Qasim Hassan

---

## 1. Project Overview

The Multimodal Retrieval-Augmented Generation (RAG) System for Pakistani Legal Research is a free-tier-friendly, end-to-end platform that ingests, indexes, and queries diverse legal documents — typed judgments, statutes, private contracts, scanned court orders, and handwritten FIRs — **in either Urdu or English, or a mix of both.**

This is a core design requirement, not an add-on: **any document that enters this system — a typed PDF, a DOCX contract, a scanned court order, or a handwritten FIR — may be in Urdu, English, or contain both languages in the same file.** Every stage of the pipeline (ingestion, OCR, chunking, embedding, retrieval, and answer generation) is built to detect and correctly handle whichever language it encounters, and to answer the lawyer back in the language they asked in.

---

## 2. Problem Being Solved

Pakistan's legal profession (130,000+ registered lawyers) still runs on largely analog workflows. A single legal research query can take 3–5 hours of manual lookup through printed journals, photocopied digests, or informal peer networks. Compounding this:

- **No searchable archive** for scanned or handwritten documents (FIRs, old court orders).
- **Search inconsistency** across existing legal databases — ~40% of retrieved cases are unique to a single database, with only 7% consistently returned across systems.
- **Urdu language and morphological complexity** — a large share of everyday legal paperwork in Pakistan (FIRs, contracts, court orders, even portions of judgments) is written in Urdu, not English, and most legal-tech NLP tools aren't built to handle it.
- **Data privacy risk** from feeding sensitive client documents into commercial AI tools.
- **Algorithmic bias risk** from AI trained on historical, potentially prejudiced legal data.
- **"Black box" distrust** — lawyers won't adopt AI they can't verify.

No existing local tool (e.g., "Legal World") addresses multimodal, bilingual ingestion, cross-document conflict detection, or citation-grounded RAG — this project targets that exact gap.

---

## 3. Solution Summary

A multimodal, bilingual RAG pipeline that takes a lawyer's natural-language question — in Urdu or English — and returns a citation-backed, verified, current, privacy-scoped answer in the same language, regardless of whether the underlying source documents were Urdu, English, or mixed.

### Example capabilities
- *"2015 کے بعد جائیداد فراڈ کے سپریم کورٹ کے مقدمات تلاش کریں"* → returns judgments with case name, court, year, paragraph number, answered in Urdu.
- *"Does clause 7 conflict with the Payment of Wages Act?"* → detects and cites the conflict, answered in English, even if the contract itself was in Urdu.
- *"کیا یہ ایف آئی آر سی آر پی سی سیکشن 154 کے تحت درست ہے؟"* → OCRs the handwritten Urdu FIR, checks against CrPC, returns a compliance checklist in Urdu.
- *"What's the punishment for cheque bounce?"* → returns the exact statute section (e.g., 489-F PPC), pulling from a statute file that may be stored in Urdu, English, or both.

---

## 4. System Architecture

### 4.1 Ingestion Pipeline — Every Document Type, Both Languages

Every incoming document — regardless of format — goes through a **language-aware extraction step** before chunking:

| Type | Tool | Language Handling |
|---|---|---|
| **Typed PDFs** (judgments, statutes, printed court orders) | PyMuPDF | Language auto-detected per page/block (Urdu script vs. Latin script); Urdu text extracted with correct right-to-left ordering preserved |
| **DOCX contracts** | python-docx | Same auto-detection; DOCX files with Urdu paragraphs (common in local contracts) are parsed without corrupting the script |
| **Scanned court orders (image PDF)** | PaddleOCR (`lang="ur"` for Urdu regions, `lang="en"` for English regions, auto-switched per detected block) | Handles printed Urdu (Nastaliq/Naskh) and printed English in the same scanned page |
| **Handwritten FIRs / bail orders (image)** | Hybrid OCR + Vision pipeline (Section 5) | Same hybrid approach, extended to also catch English words/numbers that frequently appear inside Urdu FIRs (case numbers, section numbers, English loanwords) |

**Language detection step:** before OCR/parsing even runs, each document (or each block within a scanned page) is passed through a lightweight script/language detector so the correct OCR language model is selected automatically — the system never assumes English by default.

After extraction: text is semantically chunked (500 tokens, 50 overlap) → embedded via **Mistral Embed** (which supports multilingual embeddings, so Urdu and English chunks land in the same vector space and can be retrieved together) → stored in **Qdrant Cloud** across 3 isolated collections: `case_law`, `statutes`, `client_documents`.

Every chunk's metadata includes a `language` field (`urdu`, `english`, or `mixed`), so retrieval and citation display always know what script to render.

### 4.2 Query Pipeline (LangGraph)

```
Lawyer Query (Urdu or English)
   ↓
Language Detection — identifies query language, sets response language
   ↓
Query Rewrite — cleans up the raw question (language-preserving)
   ↓
Multi-Query Expansion — generates 3–4 rephrasings, run in parallel, including
                          cross-language expansion (an Urdu query also
                          generates an English-phrased variant, and vice
                          versa, so English-only or Urdu-only source
                          documents are never missed)
   ↓
Classifier — decides which collection(s) to search
   ↓
Hybrid Search — Dense (semantic, multilingual embeddings) + Sparse BM25
                (keyword, language-aware tokenizer) + RRF Fusion, scoped by
                user/firm access
   ↓
Temporal Metadata Filter — discards repealed/outdated statute chunks
                            (works identically regardless of chunk language)
   ↓
Reranker — cross-encoder narrows top ~20 chunks to top 5
   ↓
CRAG Grader — checks relevance; if confidence < 0.7 → abstains with raw
              citations instead of guessing
   ↓
Citation Verification Node — confirms cited section/case number matches
                              retrieved chunk metadata, regardless of
                              source language
   ↓
Cross-Reference Node — compares contract clauses against statutes for
                        conflicts, even when contract is Urdu and statute
                        is English (or vice versa)
   ↓
Context Compression — strips irrelevant sentences to reduce noise
   ↓
Generate Answer — produces response with exact citations, in the SAME
                   language the lawyer asked in
   ↓
HITL Audit Node — lawyer reviews, rates, corrects before it's finalized
   ↓
Memory Update — SqliteSaver (short-term) + Qdrant (long-term summaries)
```

---

## 5. Urdu Document & FIR Support — Applies Across All Formats

The hardest input case is handwritten Urdu (cursive script, right-to-left, inconsistent handwriting), so the same hybrid safety net used for handwritten FIRs is applied consistently across **every** document type that might contain Urdu:

1. **Language + script detection** runs first — on typed PDFs and DOCX this is near-instant (text is already digital); on scanned/handwritten images it runs on the image before OCR to pick the right model.
2. **PaddleOCR (Urdu language pack)** handles printed Urdu in scans, and is the first attempt on handwriting too — fast and free.
3. **Confidence score check** — every OCR result includes a confidence score.
   - High confidence → text is indexed directly.
   - Low confidence (common with messy handwriting, poor scans, or stamped/overlapping text) → falls back to **Pixtral vision model**, which uses surrounding visual context to make a better-informed read.
4. **Second confidence check** on the Pixtral output.
   - Still low confidence → document is **flagged for manual review** rather than silently indexed with possibly wrong text.
5. **Manual Review Interface** (React frontend) — lawyer/assistant confirms or corrects the extracted text, in Urdu or English, before it enters the system.
6. **Bilingual metadata tagging** (`language: urdu / english / mixed`) ensures retrieval and generation always respect each document's original language(s).
7. **Bilingual query + answer support** — a lawyer can ask a question in Urdu or English, regardless of what language the underlying source documents are in, and receives an answer in the same language they asked in — with citations rendered in their original script.

**Validation plan:** a pilot OCR benchmark script has already been built (`benchmark.py`) to measure real CER/WER accuracy on a labeled sample of Urdu handwriting before this is relied on in production — see Section 9.

---

## 6. Reliability & Trust Features

| Feature | What It Does | Problem It Solves |
|---|---|---|
| **Confidence-Based Abstention** | If CRAG relevance score < 0.7, system returns a confidence warning + raw citations instead of a forced answer | Reduces hallucination; prompts manual verification |
| **Temporal/Amendment Metadata** | Statute chunks store `is_current`, `amended_date`, `superseded_by`; outdated law is auto-filtered | Prevents citing repealed law |
| **Citation Verification Node** | Confirms the LLM's cited section/case number matches the actual retrieved chunk | Prevents confidently-wrong citations |
| **User/Firm-Level Access Scoping** | Adds `user_id`/`firm_id` filtering on top of the 3 collections | Prevents one lawyer's client data from leaking into another's queries |
| **Human-in-the-Loop (HITL) Audit** | Lawyer reviews, rates, and can correct generated answers before they're stored/trusted | Mitigates bias amplification; adds accountability |
| **OCR/Vision Confidence Fallback** | Flags low-confidence extractions (in either language) for manual review instead of silent indexing | Prevents garbled/wrong text from corrupting the knowledge base |
| **Bilingual Language Consistency Check** | Confirms the answer language matches the query language, and that citations render in the correct script | Prevents mismatched or garbled-script answers |
| **Error/Fallback Handling** | Defined paths for empty retrieval, API rate limits (Groq fallback), and OCR/Vision failure | Ensures graceful degradation instead of silent failure |

---

## 7. Evaluation Plan

- **RAGAS framework** computes faithfulness, context recall/precision, and citation precision — run separately on Urdu-query and English-query subsets to catch any language-specific performance gap.
- A curated **30–50 query annotated test set**, split roughly evenly between Urdu and English legal questions, will benchmark the system.
- Target metrics (proposed): faithfulness ≥ 0.85, context precision ≥ 0.80, for both languages independently (not just averaged).
- The OCR/Vision pipeline is benchmarked separately on a small real sample of Urdu handwritten documents (see `benchmark.py`) to report actual CER/WER — not just assumed capability.

---

## 8. Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| Backend | FastAPI | REST endpoints for upload/chat |
| Orchestration | LangGraph | Manages the full node pipeline |
| Language Detection | `langdetect` / script-based heuristics | Routes documents/queries to the correct language handling path |
| OCR | PaddleOCR (Urdu + English language packs) | Text extraction from scans/typed images, per-block language switching |
| Vision Fallback | Mistral Pixtral (`pixtral-12b-2409`) | Handles low-confidence OCR cases, layout-heavy scans, mixed-language pages |
| Embeddings | Mistral Embed (`mistral-embed`) | Multilingual 1024-dim semantic vectors (Urdu + English in shared space) |
| Generator LLM | `mistral-small-latest` / Groq (fallback) | Final grounded answer generation, in the query's language |
| Vector DB | Qdrant Cloud (Free Tier) | Isolated collections + access scoping, language-tagged metadata |
| Reranker | BGE Reranker (local) | Cross-encoder top-5 selection |
| Short-term Memory | LangGraph SqliteSaver | Session/chat history |
| Long-term Memory | Qdrant (`user_memories`) | Past research summaries |
| Evaluation | RAGAS | Faithfulness/precision/recall scoring, per-language |
| Frontend | React + Tailwind CSS | Chat UI (Urdu + English), document viewer, HITL audit interface |
| Deployment | AWS EC2 (Free Tier) + Docker | Hosting (scoped as MVP, not production scale) |

---

## 9. Known Limitations (Acknowledged Scope)

- **Urdu handwritten OCR accuracy is being validated, not yet fully proven at scale** — a pilot benchmark script (`benchmark.py`) has been built to measure real CER/WER on labeled Urdu handwriting samples; full results are pending a labeled pilot dataset run.
- **Mixed-language documents (Urdu + English in the same page/paragraph)** are handled via per-block language detection, but edge cases (e.g., Urdu sentence with an inline English legal term) may need additional tuning of the language-switching logic.
- **Free-tier infrastructure won't scale to production** — Qdrant's 1GB free tier and an EC2 t2.micro instance are fine for an MVP/demo, but not for serving all 130,000+ lawyers in Pakistan. Scaling would require a paid tier.
- **Legal data sourcing/licensing isn't documented** — where case law and statute PDFs come from (e.g., scraping court websites) and whether that's legally permissible hasn't been addressed.
- **Statute update/versioning is manual, not automated** — the `is_current`/`superseded_by` fields exist, but there's no automated pipeline that detects amendments; it currently depends on periodic manual re-ingestion.

---

## 10. Research Foundation

- Afzal, M., Ali, S., & Ghawaas, H. G. (2025). *The Future of Legal Practice in Pakistan.* ACADEMIA International Journal for Social Sciences, 4(4), 2837–2857.
- Quteishat, E. M. A., Qtaishat, A., & Quteishat, A. M. A. (2024). *Exploring the Role of AI in Modern Legal Practice.* Journal of Electrical Systems, 20(6s), 3040–3050.
- Yu, R., & Spina Alì, G. (2019). *What's Inside the Black Box? AI Challenges for Lawyers and Researchers.* Legal Information Management, 19(1), 2–13.