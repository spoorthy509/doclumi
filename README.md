# doclumi — AI Research and Knowledge Assistant

**doclumi** is a modular, production-style **Advanced RAG (Retrieval-Augmented Generation)** application built with **Python, LangChain, Google Gemini, Hugging Face Embeddings, ChromaDB, FastAPI, and Streamlit**.

Upload multiple PDFs, research papers, Markdown/text notes, or website URLs — doclumi extracts, chunks, embeds, retrieves, reranks, verifies, cites, summarizes, compares, and synthesizes publication-ready research reports with a minimal **purple & white** interface supporting **Light and Dark modes**.

---

## Architecture Overview

```mermaid
flowchart LR
    U[User: PDFs / TXT / MD / URLs] --> L[Loaders & Cleaner]
    L --> C[Recursive Chunker + Metadata]
    C --> E[Hugging Face Embeddings<br/>all-MiniLM-L6-v2]
    E --> V[(ChromaDB Vector Store)]
    C --> B[BM25 Lexical Index]
    L --> S[(SQLite Registry & Chat History)]

    Q[User Question + Memory] --> RW[Query Rewriter]
    RW --> R1[Dense Vector Search]
    RW --> R2[BM25 Search]
    R1 --> F[Weighted RRF Hybrid Fusion]
    R2 --> F
    F --> RR[Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2]
    RR --> G[Gemini API Generator<br/>Citation-Enforced Prompt]
    G --> VR[2-Layer Context Verifier<br/>Deterministic + LLM Judge]
    VR --> UI[Streamlit UI / FastAPI REST API]
```

---

## Core Features

- **Multi-Source Ingestion & Deduplication:** Upload multiple PDFs (preserving page numbers), `.txt`, `.md`, and website URLs (including direct PDF links such as arXiv). SHA-256 content hashing prevents duplicate indexing.
- **Smart Chunking & Local Embeddings:** Uses LangChain's `RecursiveCharacterTextSplitter` with normalized `sentence-transformers/all-MiniLM-L6-v2` embeddings (zero embedding API cost, local privacy).
- **4-Stage Progressive Retrieval:** Switch live between **Semantic Vector**, **BM25 Keyword**, **Hybrid (Weighted RRF)**, and **Hybrid + Cross-Encoder Reranking**.
- **Grounded Responses with Citation Cards:** Inline `[Source N]` tags linked to expandable source cards showing exact excerpts, page numbers, and Dense / BM25 / Rerank scores.
- **Hallucination Reduction (2-Layer Verification):** Combines fast deterministic citation/overlap checks with an optional Gemini LLM-as-Judge audit to surface a **Verified Grounded**, **Partially Grounded**, or **Low Confidence** trust badge.
- **Conversational Memory & Query Rewriting:** Persists multi-session chat history in SQLite and rewrites follow-up questions into standalone search queries before retrieval.
- **Research Intelligence Studio:**
  - Single & multi-document summarization (`brief`, `structured`, `executive`) with summary caching.
  - Side-by-side comparative analysis across multiple documents.
  - Automatic structured research report generation with Markdown export (`.md`).
- **Retrieval Evaluation Lab:** Benchmark `semantic`, `bm25`, `hybrid`, and `hybrid_rerank` side-by-side with **Hit Rate@K**, **MRR**, **Precision@K**, **Recall@K**, and latency charts.
- **Dual Execution Modes:** Run **Standalone Streamlit** (one command) or **FastAPI + Streamlit** decoupled architecture with OpenAPI Swagger docs at `/docs`.
- **Minimal Purple & White UI:** Responsive layout with sidebar uploads, chat history switcher, document management hub, and true **Light / Dark mode** toggle.

---

## Incremental Development Phases

| Phase | Milestone | Key Modules |
| :--- | :--- | :--- |
| **Phase 1** | Core Config, Ingestion & Basic Semantic RAG | `config.py`, `schemas.py`, `loaders.py`, `chunking.py`, `embeddings.py`, `vectorstore.py`, `llm.py` |
| **Phase 2** | Advanced Retrieval (BM25, RRF Hybrid Fusion & Cross-Encoder Reranking) | `retriever.py` |
| **Phase 3** | Conversational Memory, Citation Prompts & Hallucination Verification | `memory.py`, `prompts.py`, `verifier.py` |
| **Phase 4** | Summarization, Multi-Doc Comparison & Research Report Generator | `research.py` |
| **Phase 5** | SQLite Persistence, FastAPI Backend & Retrieval Evaluation Suite | `storage.py`, `api/main.py`, `evaluation.py`, `pipeline.py` |
| **Phase 6** | Polished Purple & White Streamlit UI (Light/Dark) & Automated Tests | `ui/theme.py`, `ui/api_client.py`, `ui/streamlit_app.py`, `tests/` |

---

## Project Structure

```text
doclumi/
├── app/
│   ├── __init__.py
│   ├── config.py                # Typed settings loaded securely from .env
│   ├── schemas.py               # Shared Pydantic models (RAG, citations, eval, API)
│   ├── storage.py               # SQLite persistence for document metadata & chat history
│   ├── rag/
│   │   ├── loaders.py           # PDF (page-aware), TXT, MD & URL text extraction
│   │   ├── chunking.py          # Recursive chunking with rich citation metadata
│   │   ├── embeddings.py        # Cached local Hugging Face embeddings provider
│   │   ├── vectorstore.py       # Persistent ChromaDB wrapper with metadata filters
│   │   ├── retriever.py         # Semantic, BM25, Hybrid (RRF) & Cross-Encoder reranker
│   │   ├── prompts.py           # Centralized prompt templates
│   │   ├── llm.py               # Gemini API wrapper with clean error handling
│   │   ├── memory.py            # Conversational history & standalone query rewriter
│   │   ├── verifier.py          # 2-layer hallucination & context verification engine
│   │   ├── research.py          # Summarizer, comparator & research report generator
│   │   ├── evaluation.py        # Hit@K, MRR, Precision@K, Recall@K & answer F1
│   │   └── pipeline.py          # DocLumiPipeline orchestrating all phases
│   ├── api/
│   │   └── main.py              # FastAPI REST API server + OpenAPI docs
│   └── ui/
│       ├── theme.py             # Minimal purple/white Light & Dark CSS + card HTML
│       ├── api_client.py        # Unified adapter (Direct mode or FastAPI mode)
│       └── streamlit_app.py     # Complete Streamlit web interface
├── eval_datasets/
│   └── sample_eval.json         # Starter JSON benchmark dataset
├── tests/                       # Pytest unit & end-to-end API/pipeline test suite
├── .env.example                 # Environment variable template (copy to .env)
├── .gitignore                   # Protects secrets, caches, venv & local databases
├── requirements.txt             # Python dependencies
├── run_api.py                   # Convenience launcher for FastAPI backend
└── run_app.py                   # Convenience launcher for Streamlit frontend
```

---

## Installation & Setup

### 1. Prerequisites
- **Python 3.11 – 3.13** recommended (avoid bleeding-edge Python 3.15+ until ML wheels catch up).
- A **Google Gemini API key** (free tier available at [Google AI Studio](https://aistudio.google.com/apikey)).

### 2. Clone & Create a Virtual Environment

```bash
git clone https://github.com/<your-username>/doclumi.git
cd doclumi

# Windows (PowerShell) — if multiple Python versions are installed, specify 3.13:
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux:
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On first document upload or rerank query, Hugging Face will automatically download `all-MiniLM-L6-v2` (~90 MB) and `ms-marco-MiniLM-L-6-v2` (~90 MB) to your local cache. If the Cross-Encoder cannot be downloaded offline, doclumi gracefully falls back to lexical-fusion reranking.

### 4. Configure `.env`

```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

Edit `.env` and add your real Gemini API key:

```env
GEMINI_API_KEY=your_real_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

---

## Running doclumi

### Option A: Standalone Mode (Recommended — Single Command)

```bash
streamlit run app/ui/streamlit_app.py
# or: python run_app.py
```

Open `http://localhost:8501` in your browser.

### Option B: Decoupled FastAPI + Streamlit Mode

1. Set `USE_API_BACKEND=true` in `.env`.
2. Terminal 1 — Start FastAPI backend:
   ```bash
   uvicorn app.api.main:app --reload
   # or: python run_api.py
   ```
   Interactive API docs: `http://127.0.0.1:8000/docs`
3. Terminal 2 — Start Streamlit frontend:
   ```bash
   streamlit run app/ui/streamlit_app.py
   ```

---

## FastAPI Endpoint Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | System, model, document & chunk counts |
| `POST` | `/documents/upload` | Upload multiple PDF/TXT/MD files |
| `POST` | `/documents/url` | Fetch and index a website or PDF URL |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{doc_id}` | Remove document from ChromaDB & SQLite |
| `POST` | `/chat/query` | Run Advanced RAG QA with verification |
| `GET` / `POST` | `/sessions` | List or create chat sessions |
| `GET` | `/sessions/{id}/messages` | Fetch conversation history |
| `PATCH` / `DELETE` | `/sessions/{id}` | Rename or delete a chat session |
| `POST` | `/research/summarize` | Summarize one or more documents |
| `POST` | `/research/compare` | Side-by-side multi-document comparison |
| `POST` | `/research/report` | Generate cited Markdown research report |
| `POST` | `/evaluate/retrieval` | Benchmark retrieval modes (Hit@K, MRR, P@K, R@K) |

---

## Running Tests

Run the full automated test suite (runs completely offline using deterministic mocks):

```bash
pytest -v
```

---

## Security Best Practices
- `.env`, `data/`, `chroma_db/`, and `*.db` are strictly gitignored.
- Never commit API keys or private documents.
- All HTML rendered in Streamlit citation cards is escaped using `html.escape()` to prevent XSS from untrusted PDF or website text.

---

## Future Roadmap
- Optional OCR pipeline (`pytesseract` / Gemini Vision) for scanned image-only PDFs.
- Streaming token-by-token responses in Streamlit & FastAPI SSE.
- Exportable evaluation reports (CSV/JSON) and RAGAS integration.
- Docker / `docker-compose.yml` for one-command deployment.
