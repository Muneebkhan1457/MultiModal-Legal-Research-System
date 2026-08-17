# Multimodal Legal RAG System for Pakistani Law

A bilingual (Urdu + English) Retrieval-Augmented Generation system designed specifically for the Pakistani legal landscape. It ingests, indexes, and queries a variety of legal documents—including typed judgments, scanned court orders, handwritten FIRs, and contracts—providing robust, citation-grounded answers.

**Owner:** Muneeb Khan — BS Software Engineering (SSUET) + Data Science & AI Certification (SMIT, Data + AI Avengers Bootcamp)

---

## 🏗️ Architecture & Tech Stack

| Layer | Technology |
|-------|-----------|
| **Backend Framework** | FastAPI (Python 3.11+) |
| **AI Orchestration** | LangGraph (15-node advanced workflow pipeline) |
| **Vision / OCR** | PaddleOCR + Pixtral fallback for handwritten documents |
| **Embeddings** | Mistral Embed (`mistral-embed`, 1024-dimensional) |
| **Generator LLM** | Mistral (`mistral-small-latest`), Groq fallback |
| **Vector Database** | Qdrant Cloud (Collections: Case Law, Statutes, Client Documents) |
| **Reranking** | BAAI/bge-reranker-base (Local Cross-Encoder) |
| **Memory & State** | LangGraph SqliteSaver (Threaded Conversation Persistence) |
| **Frontend** | React 18 (Vite) + Tailwind CSS v4 |
| **UI Design System** | Custom "Emerald Justice" Theme |

---

## 🧠 How it Works

1. **Ingestion & Vault Storage:**
   Users upload documents (PDFs, DOCX, Images) via the React frontend. The FastAPI backend processes them based on their type: extracting text natively, applying OCR, or utilizing an AI vision model for handwritten text. The text is chunked, embedded, and stored in Qdrant. If OCR confidence is low, the document is flagged for Human-in-the-Loop (HITL) review.
2. **LangGraph Processing Pipeline:**
   When a user asks a question, it flows through a 15-node graph:
   * **Language Detection:** Identifies Urdu vs English.
   * **Query Expansion:** Rewrites and expands queries for better database retrieval.
   * **Hybrid Search & Filtering:** Finds relevant context via Qdrant and filters out outdated statutes based on timeline.
   * **Reranking & Compression:** BGE-reranker ranks the best chunks, and BM25 math natively compresses paragraphs (Urdu/English) to strip irrelevant sentences.
   * **Generation & Verification:** The LLM drafts an answer, and a strict evaluation node checks if citations were hallucinated.
3. **Human-in-the-Loop (HITL):**
   If the pipeline calculates a CRAG confidence score below 0.7, the answer is withheld. It sits in a pending queue in the "Audit Portal" where human experts can approve, edit, or reject the response before it reaches the user.

---

## 📂 Project Structure

```
legal-rag/
├── .env                        # Environment variables (API keys)
├── requirements.txt            # Python dependencies
├── README.md                   # You are here
│
├── data/
│   └── uploads/                # Local storage for user-uploaded documents
│
├── src/                        # BACKEND (FastAPI & LangGraph)
│   ├── api/                    # API endpoints (Upload, Chat, Review)
│   ├── graph/                  # The 15-node LangGraph orchestration pipeline
│   ├── indexing/               # Qdrant integration and Embeddings logic
│   ├── ingestion/              # OCR, PyMuPDF extractors, and language detection
│   └── memory/                 # SQLite integration for short-term thread memory
│
└── frontend/                   # FRONTEND (React)
    ├── package.json            # Node dependencies
    └── src/
        ├── api/                # Axios API clients
        ├── components/         # Reusable UI elements (Chat, Vault UI, RTL-aware inputs)
        ├── pages/              # ChatPage, UploadPage, ReviewPage
        └── styles/             # Tailwind & Emerald Justice styling
```

---

## 🚀 Setup & Run Instructions

### Prerequisites
- Python 3.11+
- Node.js 18+ and npm
- Required API Keys: Mistral AI, Qdrant Cloud

### 1. Backend Setup
```powershell
# Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure your environment
copy .env.example .env
# Open .env and add your MISTRAL_API_KEY, QDRANT_URL, and QDRANT_API_KEY
```

### 2. Frontend Setup
```powershell
cd frontend
npm install

# Configure your frontend environment
# Create frontend/.env with the following line:
VITE_API_BASE_URL=http://localhost:8000
```

### 3. Running the Application (Requires Two Terminals)

**Terminal 1 — Backend:**
```powershell
# Make sure your virtual environment is activated
.\venv\Scripts\activate
uvicorn src.api.main:app --reload --port 8000
```
*(Backend API Docs available at: `http://localhost:8000/docs`)*

**Terminal 2 — Frontend:**
```powershell
cd frontend
npm run dev
```
*(Frontend UI available at: `http://localhost:5173`)*

---

## 🖥️ Frontend Portals

| Portal | URL Route | Description |
|--------|-----------|-------------|
| **Research** | `/chat` | Chat interface supporting automatic Right-to-Left (RTL) rendering for Urdu. Includes clickable citation sidebars and AI confidence badges. |
| **Vault** | `/upload` | Drag-and-drop document upload with real-time status polling, OCR resolution, and storage management. |
| **Audit** | `/review` | The Human-in-the-Loop review queue. See low-confidence AI answers and approve, manually edit, or reject them. |

---

## 🛠️ Common Troubleshooting

| Symptom | Fix |
|---------|-----|
| **CORS error** | Ensure the backend `CORSMiddleware` in `main.py` explicitly allows `http://localhost:5173`. |
| **Mistral/Qdrant call fails** | Double-check your API keys in the `.env` file. Ensure there are no spaces or quotes. |
| **Frontend is a blank page** | Check that `VITE_API_BASE_URL` is correctly set in `frontend/.env`. |
| **Urdu text displays LTR** | RTL is applied dynamically based on the language metadata passed by the backend. Ensure your language detection node is not failing. |
| **Cross-Encoder downloads 1.1GB** | This is completely normal on the first run! The BAAI/bge-reranker-base is being downloaded to your local machine. |statute_mixed.pdf` — Mixed Urdu/English statute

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
