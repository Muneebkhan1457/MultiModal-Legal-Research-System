# Multimodal RAG System for Pakistani Legal Research
# MASTER BUILD GUIDE (v2) — End-to-End, React Frontend + FastAPI Backend

**Owner:** Muneeb Khan — BS Software Engineering (SSUET) + Data Science & AI Certification (SMIT, Data + AI Avengers Bootcamp, Mentor: Qasim Hassan)
**Reference doc:** `Multimodal_RAG_Project_Description_Bilingual.md` (source of truth for *what* the system does). **This file governs *how*, *in what order*, and *the exact frontend-backend contract* it gets built with.**

**What's new in v2:** Frontend is confirmed as **React (Vite) + Tailwind CSS**. This version adds a full React component/folder structure and a locked-down **API contract** so the frontend and backend integrate cleanly with zero guessing — the coding agent should build the backend endpoints exactly as specified here, and the React app should call them exactly as specified here.

**AMENDMENT (mid-Phase 8, confirmed):** The visual design for the frontend is no longer generic/agent-designed. Muneeb generated a UI design using **Stitch** and exported it into the project (folder name/location to be confirmed by whichever agent picks this up — check project root for `stitch_design/` or similar). **This exported Stitch design is the visual source of truth for all Phase 8 screens (Chat/Research, Upload/Vault, Review/Audit) — colors, fonts, layout, component structure, icon set.** Confirmed Stitch design tokens already extracted and in use: emerald primary palette (`#003527`, `#064e3b`), surface `#f8faf6`, Playfair Display (headings/brand) + Inter (body) fonts, Material Symbols icons, glass-panel effects. The page names in the Stitch design map to our routes as: **Research = /chat, Vault = /upload, Audit = /review**.

The React code underneath must still be simple/beginner-friendly per Part A, and must still integrate with the real backend exactly per Part E — only the *visual layer* comes from Stitch, not the *data layer*. Any coding agent picking up Phase 8 work must locate and read the Stitch design folder BEFORE writing or rewriting any frontend code, and must not fall back to generic/default Tailwind styling. If the Stitch folder can't be found, STOP and ask Muneeb for its exact path rather than guessing or reverting to a generic design.

---

## PART A — RESTRICTIONS (Read First, Follow Always)

1. **Beginner-first code.** Muneeb is still learning. No clever abstractions, no unnecessary design patterns, no deep class hierarchies. Plain functions, flat files, obvious naming — this applies to React components too (plain function components + hooks, no Redux, no complex state managers).

2. **Phased build — never build it all at once.** Build **one phase per session** (Part D). Do not silently continue into the next phase.

3. **Stop-and-report after every phase.** At the end of each phase:
   - Summarize in plain language what was built and why.
   - List every file created or changed.
   - Give Muneeb one simple way to test it (a command, a click-path, a sample input/output).
   - **Wait for Muneeb to explicitly say "next phase" before continuing.**

4. **No forward dependencies.** Each phase must run and be testable using only what exists so far. Stub/mock anything from a later phase and say so.

5. **No premature scaffolding.** Don't create the full folder tree (Part B) up front. Grow it phase by phase.

6. **Secrets discipline.** All API keys go only in `.env` files (backend `.env`, frontend `frontend/.env`), never hardcoded, never committed. `.gitignore` excludes both from Phase 0 onward.

7. **Free-tier only**, unless Muneeb explicitly asks otherwise (mainly relevant to optional Phase 9).

8. **Do not swap the confirmed tech stack** (Part C) without asking first.

9. **No production concerns before Phase 9** — no auth, no multi-tenancy enforcement, no rate-limiting, no CI/CD, no Kubernetes.

10. **Never commit or fabricate real client/case data.** Test documents must be clearly synthetic.

11. **Comment generously**, especially LangGraph nodes, OCR confidence logic, bilingual handling, and — new in v2 — the React data-fetching logic (Muneeb is newer to frontend than backend).

12. **Keep Part E (API Contract) and Part F (Local Run) current.** Any time an endpoint, request/response shape, or run step changes, the agent updates this same file, same phase.

13. **The API contract in Part E is locked.** If the agent needs to change a request/response shape while building, it must say so explicitly in the phase summary and update Part E — never silently drift the frontend and backend apart.

14. Ambiguity → simplest reasonable choice, explained in the phase summary, keep moving.

---

## PART B — Target Folder Structure

```
legal-rag/
│
├── .env                        # backend API keys (never committed)
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw_documents/          # synthetic sample files
│   └── sample_queries.json
│
├── src/                        # BACKEND (FastAPI)
│   ├── ingestion/
│   │   ├── extract_pdf.py
│   │   ├── extract_docx.py
│   │   ├── ocr_scanned.py
│   │   ├── ocr_handwritten.py
│   │   ├── language_detect.py
│   │   └── chunker.py
│   ├── indexing/
│   │   ├── embed.py
│   │   └── qdrant_store.py
│   ├── graph/
│   │   ├── state.py
│   │   ├── nodes/
│   │   └── pipeline.py
│   ├── memory/
│   │   ├── short_term.py
│   │   └── long_term.py
│   ├── eval/
│   │   ├── benchmark_ocr.py
│   │   └── ragas_eval.py
│   └── api/
│       ├── main.py             # FastAPI app, CORS, router includes
│       ├── routes/
│       │   ├── documents.py    # /documents/* endpoints
│       │   ├── chat.py         # /chat/* endpoints
│       │   └── review.py       # /review/* (HITL) endpoints
│       └── schemas.py          # Pydantic request/response models (see Part E)
│
├── frontend/                   # FRONTEND (React + Vite + Tailwind)
│   ├── .env                    # VITE_API_BASE_URL
│   ├── index.html
│   ├── package.json
│   ├── tailwind.config.js
│   └── src/
│       ├── main.jsx
│       ├── App.jsx             # routes: /chat, /upload, /review
│       ├── api/
│       │   └── client.js       # single place all fetch() calls live
│       ├── pages/
│       │   ├── ChatPage.jsx
│       │   ├── UploadPage.jsx
│       │   └── ReviewPage.jsx
│       ├── components/
│       │   ├── ChatMessage.jsx
│       │   ├── ChatInput.jsx
│       │   ├── CitationList.jsx
│       │   ├── FileUploadBox.jsx
│       │   ├── DocumentStatusBadge.jsx
│       │   └── ReviewCard.jsx
│       └── styles/
│           └── index.css       # Tailwind imports
│
└── tests/
```

**React rule of thumb:** one `.jsx` file = one component. `pages/` are full screens wired to routes; `components/` are small reusable pieces. All backend calls go through `src/api/client.js` — no `fetch()` calls scattered inside components. This keeps it simple to debug and easy for Muneeb to find "where does this talk to the backend."

---

## PART C — Confirmed Tech Stack

| Layer | Technology |
|---|---|
| Backend framework | FastAPI |
| Orchestration | LangGraph |
| Language detection | `langdetect` + Urdu Unicode-range heuristics |
| OCR | PaddleOCR (`lang="ur"`, `lang="en"`) |
| Vision fallback | Mistral Pixtral (`pixtral-12b-2409`) |
| Embeddings | Mistral Embed (`mistral-embed`) |
| Generator LLM | `mistral-small-latest`, Groq fallback |
| Vector DB | Qdrant Cloud (free tier) |
| Reranker | BGE Reranker (local) |
| Short-term memory | LangGraph `SqliteSaver` |
| Long-term memory | Qdrant `user_memories` |
| Evaluation | RAGAS |
| **Frontend** | **React 18 (Vite) + Tailwind CSS**, plain `fetch()` for API calls — no Redux, no React Query, no Axios unless Muneeb later asks for it |
| Deployment (Phase 9, optional) | Docker → AWS EC2 free tier |

---

## PART D — THE PHASES (build one at a time, in order)

### Phase 0 — Project Skeleton
- `src/`, `data/`, `tests/` folders only.
- `requirements.txt`: `fastapi`, `uvicorn`, `python-dotenv`.
- `.env.example` with all eventual backend keys.
- `.gitignore` (venv, `.env`, `frontend/.env`, `__pycache__`, `frontend/node_modules`, `data/raw_documents/*` except `.gitkeep`).
- `src/api/main.py`: `GET /health` → `{"status": "ok"}`, plus `CORSMiddleware` pre-configured to allow `http://localhost:5173` (frontend origin) even though there's no frontend yet — save Muneeb the CORS headache later.
- `README.md` with venv/install/run steps.
- Create Part F of this file (below) with basic backend-only run steps.

**Test:** run server, hit `/health`.

---

### Phase 1 — Ingestion (Typed Documents Only)
Same as before — `language_detect.py`, `extract_pdf.py`, `extract_docx.py`, `chunker.py`, sample files, `run_ingestion_test.py`.

**Test:** run script, see tagged chunks. No API, no frontend yet.

---

### Phase 2 — OCR (Scanned + Handwritten)
`ocr_scanned.py`, `ocr_handwritten.py` with confidence fallback (PaddleOCR → Pixtral → manual review flag). Extend chunk metadata. Extend test script.

**Test:** run on scanned/handwritten samples, confirm confidence scores + flagging.

---

### Phase 3 — Embeddings + Qdrant Storage
`embed.py`, `qdrant_store.py` (3 collections + full metadata), `run_indexing_test.py`.

**Test:** verify chunks land in Qdrant, manual search returns results.

---

### Phase 4 — LangGraph Query Pipeline (node by node)
- **4a.** `state.py` — TypedDict state schema.
- **4b.** Nodes 1-3: Language Detection → Query Rewrite → Multi-Query Expansion.
- **4c.** Nodes 4-6: Classifier → Hybrid Search → Temporal Filter.
- **4d.** Nodes 7-8: Reranker → CRAG Grader (abstain < 0.7).
- **4e.** Nodes 9-10: Citation Verification → Cross-Reference.
- **4f.** Node 11: Context Compression → Generate Answer.
- **4g.** `pipeline.py` — compiled graph with conditional routing.

**Test (end of Phase 4):** one Urdu + one English query through full graph, correct-language cited answers, one abstention example.

---

### Phase 5 — Memory + HITL Audit Node
`short_term.py` (SqliteSaver), `long_term.py` (Qdrant memories), HITL `interrupt` node (CLI-simulated review for now).

**Test:** 2-turn conversation retains context; rejected answers aren't memorized.

---

### Phase 6 — Backend API Layer (this is what the React app will call — build exactly per Part E)
- `src/api/schemas.py`: Pydantic models exactly matching Part E.
- `src/api/routes/documents.py`, `chat.py`, `review.py`.
- Wire routers into `src/api/main.py`.
- Test every endpoint via FastAPI's `/docs` Swagger UI **before** touching the frontend.

**Test:** upload a doc and run a chat query entirely through `/docs`, no frontend needed yet.

---

### Phase 7 — Evaluation
`benchmark_ocr.py`, `sample_queries.json` (30-50, half Urdu/half English), `ragas_eval.py`.

**Test:** run eval, get metrics report vs. targets (faithfulness ≥ 0.85, context precision ≥ 0.80).

---

### Phase 8 — React Frontend (built against the Phase 6 API, sub-phased)

**(Per the Amendment above: from 8a onward, ALL visual work follows the exported Stitch design — read it first, every sub-phase, don't default to generic Tailwind styling.)**

- **8a. Scaffold + Stitch theme.** `npm create vite@latest frontend -- --template react`, install Tailwind, apply Stitch design tokens (colors, fonts, icon set) into the Tailwind theme/config. Set up `App.jsx` with 3 routes (`/chat`, `/upload`, `/review`) using `react-router-dom`, navigation styled per the Stitch top-nav design. `frontend/.env` with `VITE_API_BASE_URL=http://localhost:8000`. `src/api/client.js` with three functions: `uploadDocument()`, `sendChatMessage()`, `submitReview()` — matching Part E exactly. **Status: DONE — Stitch theme (emerald palette, Playfair Display + Inter, Material Symbols) applied; nav matches Stitch top-nav; running locally.**
  **Test:** pages render with Stitch styling, routes switch, no backend calls yet.

- **8b. Upload page (Vault).** Build the Stitch "Vault" layout: dashed dropzone, recent activity table, "Needs Review" widget, storage bar — using real components (`FileUploadBox.jsx`, `DocumentStatusBadge.jsx`) wired to `client.js`, not static Stitch markup.
  **Test:** upload a real sample file, see status update from the real backend, displayed in the Stitch-styled table/widgets.

- **8c. Chat page (Research).** Build the Stitch "Research" layout: two-column chat + citations sidebar, glass cards, message bubbles, confidence badges — using real components (`ChatInput.jsx`, `ChatMessage.jsx`, `CitationList.jsx`). `ChatPage.jsx` keeps message history in local component state (`useState`), calls `sendChatMessage()`, renders answer + citations + confidence in the Stitch visual style.
  **Test:** ask an English question, then an Urdu question, see real cited answers styled per Stitch.

- **8d. Review page (Audit).** Build the Stitch "Audit" layout: bento metric grid (Pending/Accuracy/Confidence), review queue cards with query/AI answer/citations/action buttons (`ReviewCard.jsx`). `ReviewPage.jsx` fetches pending HITL items and calls `submitReview()`.
  **Test:** an answer generated in 8c shows up here; approving/edit/reject all work and reflect in the backend, styled per Stitch.

- **8e. Polish pass.** Loading states, error states (e.g. backend down, upload failed) styled consistently with the Stitch design, basic responsive layout, Urdu text rendering right-to-left correctly (`dir="rtl"` conditionally applied based on detected language) — check this against the Stitch design's own handling of Urdu/mixed content if it shows any.
  **Test:** disconnect backend and confirm the UI shows a Stitch-styled friendly error instead of breaking; confirm Urdu text displays right-to-left.

**Update Part F** with the full two-terminal local run instructions once 8a is done, and re-confirm it after 8e.

---

### Phase 9 — Production Polish (OPTIONAL, only if Muneeb explicitly asks)
Docker + Compose, AWS EC2 free tier, GitHub Actions CI/CD, Kubernetes only if truly needed for the resume story.

---

## PART E — API Contract (locked — backend and frontend must both follow this exactly)

Base URL (local): `http://localhost:8000`

### 1. Upload a document
`POST /documents/upload`
Request: `multipart/form-data`, field name `file`
Response `200`:
```json
{
  "document_id": "doc_abc123",
  "filename": "sample_fir.jpg",
  "status": "processing"
}
```
Frontend then polls (or the agent may add a simple `GET /documents/{document_id}/status` in Phase 6 if polling is needed):
```json
{
  "document_id": "doc_abc123",
  "status": "indexed",
  "language": "urdu",
  "needs_manual_review": false,
  "ocr_confidence": 0.94
}
```
`status` values: `"processing"` | `"indexed"` | `"needs_manual_review"` | `"failed"`

### 1b. List all documents
`GET /documents`
Response `200`:
```json
[
  {
    "document_id": "doc_abc123",
    "status": "indexed",
    "language": "urdu",
    "needs_manual_review": false,
    "ocr_confidence": 0.94,
    "collection": "client_documents",
    "extracted_text": "Extracted OCR text here"
  }
]
```

### 2. Send a chat message
`POST /chat`
Request:
```json
{
  "conversation_id": "conv_xyz",   // null/omit for a new conversation
  "message": "2015 کے بعد جائیداد فراڈ کے سپریم کورٹ کے مقدمات تلاش کریں"
}
```
Response `200`:
```json
{
  "conversation_id": "conv_xyz",
  "message_id": "msg_001",
  "answer": "...",
  "language": "urdu",
  "confidence": 0.81,
  "abstained": false,
  "citations": [
    { "source": "Case Name v. State", "court": "Supreme Court", "year": 2016, "paragraph": 12 }
  ],
  "pending_review": true
}
```
If `confidence < 0.7`, `abstained: true` and `answer` contains a short note plus `citations` are still returned (raw citations without a forced synthesized claim).

### 3. Submit a HITL review
`POST /review/{message_id}`
Request:
```json
{
  "action": "approve",     // "approve" | "edit" | "reject"
  "edited_answer": null    // required only if action is "edit"
}
```
Response `200`:
```json
{ "message_id": "msg_001", "status": "approved" }
```

### 4. List pending reviews (for the Review page)
`GET /review/pending`
Response `200`:
```json
[
  { "message_id": "msg_001", "conversation_id": "conv_xyz", "answer": "...", "confidence": 0.81 }
]
```

### 5. Resolve manual review document
`POST /documents/{document_id}/resolve`
Request:
```json
{
  "corrected_text": "Corrected OCR text here"
}
```
Response `200`:
```json
{
  "document_id": "doc_abc123",
  "status": "processing",
  "message": "Re-indexing document with corrected text has started in the background."
}
```

### Error shape (all endpoints)
```json
{ "error": "short machine-readable code", "message": "human-readable explanation" }
```
Frontend `client.js` should check for this shape on non-200 responses and surface `message` in the UI.

**Rule for the agent:** build Phase 6 endpoints to return exactly these shapes. If a field genuinely needs to change while building, update this Part E in the same phase and flag the change clearly in the phase summary — don't let frontend and backend silently diverge.

---

## PART F — Local Run Instructions (agent keeps this current every phase)

### Prerequisites
| Tool | Why |
|---|---|
| Python 3.11 or 3.12 (not 3.14) | Backend |
| Node.js 18+ and npm | Frontend (from Phase 8) |
| Git | Version control |
| Docker Desktop (optional) | Only for local Qdrant instead of Qdrant Cloud |

Accounts (free tier): Mistral AI, Groq, Qdrant Cloud.

### First-time setup
```powershell
git clone <your-repo-url> legal-rag
cd legal-rag

python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

copy .env.example .env
# fill MISTRAL_API_KEY, GROQ_API_KEY, QDRANT_URL, QDRANT_API_KEY

cd frontend
npm install
# create frontend/.env with: VITE_API_BASE_URL=http://localhost:8000
cd ..
```

Optional local Qdrant:
```powershell
docker run -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

### Running every day (two terminals)
**Terminal 1 — backend**
```powershell
cd legal-rag
venv\Scripts\activate
uvicorn src.api.main:app --reload --port 8000
```
**Terminal 2 — frontend**
```powershell
cd legal-rag/frontend
npm run dev
```
Backend: `http://localhost:8000/health` (Swagger docs at `/docs`) · Frontend: `http://localhost:5173`

### End-to-end test (once Phase 8 is done)
1. Open `http://localhost:5173`
2. Upload page → upload a sample file → see status go to "indexed" (or "needs manual review")
3. Chat page → ask a question in English, then in Urdu → see cited answer, correct language, correct text direction
4. Review page → see the answer pending → approve or edit it

### Common problems
| Symptom | Cause | Fix |
|---|---|---|
| CORS error | Backend not allowing frontend origin | Confirm `CORSMiddleware` in `src/api/main.py` allows `http://localhost:5173` (set up in Phase 0) |
| `ModuleNotFoundError` | venv not active / deps missing | Re-activate venv, `pip install -r requirements.txt` |
| Mistral/Groq call fails | Bad `.env` key | Check `.env`, no quotes/spaces |
| Qdrant connection error | Wrong URL/key or local Docker not running | Check Qdrant Cloud dashboard or restart container |
| PaddleOCR install fails | Wrong Python version | Use 3.11/3.12; `pip install paddlepaddle` then `paddleocr` |
| Frontend blank page | Missing `VITE_API_BASE_URL` | Check `frontend/.env`, restart `npm run dev` |
| Frontend shows data but Urdu text is left-to-right | `dir="rtl"` not applied | Check Phase 8e polish — should switch direction based on `language` field from API response |
| Port already in use | Old process running | Close old terminal, or change port and update `VITE_API_BASE_URL` |
| Agent says frontend "isn't running" / gets stuck starting it | The agent tried to manage a background dev-server process through its own terminal/chat tool and got confused (e.g. tried a second port when the first one actually already started fine) | **Muneeb should run `npm run dev` (and `uvicorn ...`) himself in his own persistent terminal windows, not rely on the agent to start/manage long-running dev servers.** Whatever port Vite prints (5173, 5174, etc. — it auto-increments if one is busy) is the one to open in the browser. Tell the agent to stop trying to start/restart the dev server itself once it's confirmed the code is correct — running it is Muneeb's job from here on. |

---

## PART G — How Muneeb Should Start This With the Coding Agent

First message to send the agent:
> "Read MASTER_BUILD_GUIDE_Multimodal_Legal_RAG_v2.md in full — Part A restrictions, Part E API contract, and Part D phases — before writing any code. Also read Multimodal_RAG_Project_Description_Bilingual.md for the full system spec. Start with Phase 0 only. Stop after Phase 0, summarize what you built, tell me how to test it, and confirm Part F is accurate. Wait for me to say 'next phase.'"

Then say "next phase" after reviewing and testing each phase's summary.