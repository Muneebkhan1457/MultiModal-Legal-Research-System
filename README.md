# Multimodal RAG System for Pakistani Legal Research

A bilingual (Urdu + English) Retrieval-Augmented Generation system that ingests, indexes, and queries legal documents — typed judgments, scanned court orders, handwritten FIRs, and contracts — with citation-grounded answers.

**Owner:** Muneeb Khan — BS Software Engineering (SSUET) + Data Science & AI Certification (SMIT, Data + AI Avengers Bootcamp)

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI |
| Orchestration | LangGraph (15-node pipeline) |
| OCR | PaddleOCR + Mistral Pixtral fallback |
| Embeddings | Mistral Embed (`mistral-embed`, 1024-dim) |
| Generator LLM | `mistral-small-latest`, Groq fallback |
| Vector DB | Qdrant Cloud (free tier) — 3 collections + `user_memories` |
| Reranker | BGE Reranker (local) |
| Memory | LangGraph SqliteSaver (short-term) + Qdrant (long-term) |
| Frontend | React 18 (Vite) + Tailwind CSS v4 |
| Design | Stitch "Emerald Justice" theme |
| Deployment | Docker → AWS EC2 free tier (optional) |

---

## Project Structure

```
legal-rag/
├── .env                        # API keys (never committed)
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
├── PROGRESS.md                 # Build status & verification
│
├── data/
│   ├── raw_documents/          # Sample files for testing
│   └── sample_queries.json     # 50 evaluation queries
│
├── src/                        # BACKEND (FastAPI)
│   ├── ingestion/              # PDF/DOCX extraction, OCR, chunking
│   │   ├── extract_pdf.py
│   │   ├── extract_docx.py
│   │   ├── ocr_scanned.py
│   │   ├── ocr_handwritten.py
│   │   ├── language_detect.py
│   │   └── chunker.py
│   ├── indexing/               # Embeddings + Qdrant storage
│   │   ├── embed.py
│   │   └── qdrant_store.py
│   ├── graph/                  # LangGraph pipeline (15 nodes)
│   │   ├── state.py
│   │   ├── nodes/
│   │   └── pipeline.py
│   ├── memory/                 # Short-term + long-term memory
│   │   ├── short_term.py
│   │   └── long_term.py
│   ├── eval/                   # Evaluation (RAGAS, OCR benchmark)
│   │   ├── benchmark_ocr.py
│   │   └── ragas_eval.py
│   └── api/                    # FastAPI routes
│       ├── main.py
│       ├── schemas.py
│       └── routes/
│           ├── documents.py    # POST /documents/upload, GET /documents/{id}/status
│           ├── chat.py         # POST /chat
│           └── review.py       # POST /review/{id}, GET /review/pending
│
├── frontend/                   # FRONTEND (React + Vite + Tailwind)
│   ├── .env                    # VITE_API_BASE_URL
│   ├── index.html
│   ├── package.json
│   └── src/
│       ├── main.jsx            # Entry point, BrowserRouter, ErrorBoundary
│       ├── App.jsx             # Navigation + Routes (/chat, /upload, /review, 404)
│       ├── api/
│       │   └── client.js       # All backend API calls
│       ├── pages/
│       │   ├── ChatPage.jsx    # Research — real backend, citations sidebar
│       │   ├── UploadPage.jsx  # Vault — drag-drop upload, status polling
│       │   └── ReviewPage.jsx  # Audit — HITL review queue, approve/edit/reject
│       ├── components/
│       │   ├── ChatInput.jsx        # Urdu RTL-aware text input
│       │   ├── ChatMessage.jsx      # Message bubble with confidence/language badges
│       │   ├── CitationList.jsx     # Clickable citations with chunk content
│       │   ├── DocumentStatusBadge.jsx
│       │   ├── ErrorBoundary.jsx    # Crash recovery
│       │   └── FileUploadBox.jsx    # Drag-drop with validation
│       └── styles/
│           └── index.css       # Stitch emerald theme tokens
│
├── stitch_design/              # Stitch UI design source
│   ├── emerald_justice/
│   ├── vault_emerald_justice/
│   ├── research_emerald_justice/
│   └── audit_emerald_justice/
│
└── tests/
```

---

## LangGraph Pipeline (15 Nodes)

```
Query → Memory Load → Language Detection → Query Rewrite →
Multi-Query Expansion → Classifier → Hybrid Search →
Temporal Filter → Reranker → CRAG Grader →
Citation Verification → Cross-Reference → Context Compression →
Answer Generation → HITL Review → Short-term Memory Save
```

Key features:
- **Bilingual**: Urdu + English in same pipeline, same vector space
- **Confidence-based abstention**: CRAG score < 0.7 → returns raw citations instead of hallucinated answer
- **HITL review**: Low-confidence answers require human approval before storage

---

## API Contract

Base URL: `http://localhost:8000`

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/documents/upload` | POST | Upload a document (multipart) |
| `/documents/{id}/status` | GET | Poll document processing status |
| `/chat` | POST | Send a legal query |
| `/review/pending` | GET | List pending HITL reviews |
| `/review/{message_id}` | POST | Submit review decision |

All endpoints return `{ "error": "...", "message": "..." }` on non-200 responses.

---

## Setup & Run

### Prerequisites
- Python 3.11 or 3.12
- Node.js 18+ and npm
- Accounts: Mistral AI, Qdrant Cloud (free tier)

### Backend Setup
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Fill in: MISTRAL_API_KEY, QDRANT_URL, QDRANT_API_KEY
```

### Frontend Setup
```powershell
cd frontend
npm install
# Create frontend/.env with: VITE_API_BASE_URL=http://localhost:8000
```

### Running (Two Terminals)

**Terminal 1 — Backend:**
```powershell
.\.verify_venv\Scripts\python.exe -m uvicorn src.api.main:app --reload --port 8000
```
Swagger docs: `http://localhost:8000/docs`

**Terminal 2 — Frontend:**
```powershell
cd frontend
npm run dev
```
Browser: `http://localhost:5173`

---

## Frontend Pages

| Route | Page | Features |
|-------|------|----------|
| `/chat` | Research | Chat interface, Urdu/English, citations sidebar, confidence badges, mobile support |
| `/upload` | Vault | Drag-drop upload, file validation, status polling, recent activity table |
| `/review` | Audit | HITL review queue, pending count, avg confidence, Approve/Edit/Reject actions |

### Design
- **Theme**: Stitch "Emerald Justice" — emerald `#003527`, surface `#f8faf6`
- **Fonts**: Playfair Display (headings), Inter (body)
- **Icons**: Material Symbols Outlined
- **Effects**: Glass-panel cards, backdrop blur, smooth transitions

---

## Build Status

| Phase | Status |
|-------|--------|
| 0 — Project Skeleton | ✅ Complete |
| 1 — Ingestion (PDF/DOCX) | ✅ Complete |
| 2 — OCR (Scanned + Handwritten) | ✅ Complete (PaddleOCR deferred) |
| 3 — Embeddings + Qdrant | ✅ Complete |
| 4 — LangGraph Pipeline | ✅ Complete |
| 5 — Memory + HITL | ✅ Complete |
| 6 — Backend API | ✅ Complete |
| 7 — Evaluation | ⚠️ Deferred |
| 8a — Stitch Design | ✅ Complete |
| 8b — Upload/Vault Page | ✅ Complete |
| 8c — Chat/Research Page | ✅ Complete |
| 8d — Review/Audit Page | ✅ Complete |
| 8e — Polish | ✅ Complete |
| 9 — Production | ❌ Optional |

---

## Testing

Sample documents are in `data/raw_documents/`:
- `sample_typed_judgment_english.pdf` — English property law judgment
- `sample_contract_urdu.docx` — Urdu contract
- `sample_statute_mixed.pdf` — Mixed Urdu/English statute

Try queries like:
- "What are property rights in Pakistan?"
- "What did the court say about bona fide purchasers?"
- `2015 کے بعد جائیداد فراڈ کے سپریم کورٹ کے مقدمات تلاش کریں`

---

## Common Issues

| Symptom | Fix |
|---------|-----|
| CORS error | Backend `CORSMiddleware` must allow `http://localhost:5173` |
| Mistral/Groq call fails | Check API keys in `.env` (no quotes/spaces) |
| Qdrant connection error | Check Qdrant Cloud dashboard or start local Docker |
| Frontend blank page | Check `VITE_API_BASE_URL` in `frontend/.env` |
| Urdu text left-to-right | `dir="rtl"` applied based on `language` field from API |
