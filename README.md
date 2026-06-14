# 🐍 Python Q&A Assistant

> AI-powered Python programming Q&A for data science learners — built with Groq (LLaMA 3.1 8B), ChromaDB, LangChain RAG, and FastAPI.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-green)
![LangChain](https://img.shields.io/badge/LangChain-1.3.7-orange)
![Groq](https://img.shields.io/badge/LLM-Groq%20LLaMA%203.1-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Table of Contents
1. [What This Is](#what-this-is)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Local Setup & Run](#local-setup--run)
5. [API Reference](#api-reference)
6. [Testing](#testing)
7. [Deploy to GitHub (Public Repo)](#deploy-to-github-public-repo)
8. [Deploy Live (Render / Railway)](#deploy-live-render--railway)
9. [Scaling Strategy](#scaling-strategy)

---

## What This Is

A Retrieval-Augmented Generation (RAG) system that answers Python programming questions by:
1. Embedding the question using `sentence-transformers/all-MiniLM-L6-v2` (free, local)
2. Searching a ChromaDB vector store of Stack Overflow Q&A pairs
3. Sending the retrieved context + question to **Groq LLaMA 3.1 8B** (free API)
4. Returning a grounded, accurate answer via FastAPI REST API

**100% free — no OpenAI, no paid APIs.**

---

## Architecture

```
User Question (POST /ask)
        │
        ▼
  FastAPI Endpoint
        │
        ▼
sentence-transformers        ← free, runs locally
  (embed question)
        │
        ▼
ChromaDB Vector Store        ← local, persisted to ./chroma_db
  similarity_search()
  Top-K Stack Overflow docs
        │
        ▼
LangChain Prompt Template
  (context + question)
        │
        ▼
Groq API — LLaMA 3.1 8B      ← free tier, ~500ms
  (generate answer)
        │
        ▼
JSON Response
  { answer, sources, latency_ms }
```

---

## Project Structure

```
python-qa-assistant/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app — all endpoints
│   └── rag_pipeline.py      # RAG core: embed → retrieve → generate
├── data/
│   └── sample_qa.json       # 25 curated Stack Overflow Python Q&A pairs
├── tests/
│   └── test_api.py          # 25 pytest tests (health + queries + edge cases)
├── scripts/
│   └── ingest_dataset.py    # Kaggle CSV → JSON ingestion script
├── test_results/
│   └── test_queries.md      # 10 live test queries with real responses
├── .env.example             # Environment variable template
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Local Setup & Run

### Prerequisites
- Python 3.11 or 3.12 (3.14 NOT recommended — missing wheels for chromadb/pandas)
- Git
- Free Groq API key from https://console.groq.com

### Step 1 — Clone the repo
```bash
git clone https://github.com/Amit-S-Tomar/python-qa-assistant.git
cd python-qa-assistant
```

### Step 2 — Create virtual environment

**Linux / Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell):**
```powershell
py -3.12 -m venv venv
venv\Scripts\activate
```

You should see `(venv)` in your terminal prompt.

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```
> First install takes 3–5 minutes (sentence-transformers downloads ~90MB model).

**Windows-specific — if pandas fails to build:**
```powershell
pip install "pandas>=2.0.0" --only-binary=:all:
pip install -r requirements.txt
```

### Step 4 — Configure environment variables
```bash
# Linux/Mac
cp .env.example .env

# Windows PowerShell
copy .env.example .env
```

Open `.env` and add your Groq API key:
```env
GROQ_API_KEY=gsk_your_actual_key_here
GROQ_MODEL=llama-3.1-8b-instant
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=./chroma_db
DATA_PATH=./data/sample_qa.json
TOP_K_RESULTS=5
```

> ⚠️ Rules for the `.env` file:
> - No quotes around values: `GROQ_API_KEY=gsk_abc` ✅ not `GROQ_API_KEY="gsk_abc"` ❌
> - No spaces around `=`: `GROQ_API_KEY=gsk_abc` ✅ not `GROQ_API_KEY = gsk_abc` ❌

**Verify key is loaded:**
```bash
python -c "from dotenv import load_dotenv; import os; load_dotenv(); print(os.getenv('GROQ_API_KEY')[:8])"
```
Should print `gsk_xxxx` — first 8 characters of your key.

### Step 5 — (Optional) Ingest full Kaggle dataset

The repo ships with 25 curated Q&A pairs. For the full Stack Overflow dataset:

1. Download from: https://www.kaggle.com/datasets/stackoverflow/pythonquestions
2. Extract `Answers.csv` and `Questions.csv`
3. Run:
```bash
python scripts/ingest_dataset.py \
  --answers D:\final QA Assistant Analytics Vidya\data\Answers.csv \
  --questions D:\final QA Assistant Analytics Vidya\data\Questions.csv \
  --output data/sample_qa.json \
  --limit 5000
```

### Step 6 — Start the server
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Expected startup output:**
```
INFO | Starting up — initializing RAG pipeline...
INFO | Initializing embeddings model: all-MiniLM-L6-v2
INFO | Initializing Groq LLM: llama-3.1-8b-instant
INFO | Building vector store from dataset...
INFO | Loaded 25 Q&A documents
INFO | Vector store built and persisted at ./chroma_db
INFO | RAG pipeline ready.
INFO | Uvicorn running on http://0.0.0.0:8000
```

> Second startup is much faster — model and vector store are cached locally.

### Step 7 — Test it works

Open browser → **http://localhost:8000/docs** (Swagger UI)

Or use curl:
```bash
# Health check
curl http://localhost:8000/health

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I read a CSV file in Python?"}'
```

**Windows PowerShell:**
```powershell
curl -X POST http://localhost:8000/ask `
  -H "Content-Type: application/json" `
  -d "{\"question\": \"How do I read a CSV file in Python?\"}"
```

---

## API Reference

### `GET /health`
Check service status and vector store info.

**Response:**
```json
{
  "status": "healthy",
  "model": "groq/llama-3.1-8b-instant",
  "vector_store": "chromadb",
  "documents_indexed": 25,
  "version": "1.0.0"
}
```

### `POST /ask`
Ask a Python programming question.

**Request body:**
```json
{
  "question": "How do I use list comprehensions in Python?",
  "top_k": 5
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `question` | string | ✅ | Python question (5–1000 chars) |
| `top_k` | integer | ❌ | Context docs to retrieve (1–10, default 5) |

**Response:**
```json
{
  "question": "How do I use list comprehensions in Python?",
  "answer": "List comprehensions provide a concise way to create lists...",
  "sources": [
    {
      "rank": 1,
      "question": "How do I use list comprehensions in Python?",
      "tags": "python, list-comprehension",
      "source": "stackoverflow"
    }
  ],
  "model": "groq/llama-3.1-8b-instant",
  "context_docs_used": 5,
  "latency_ms": 843.21
}
```

### `POST /reload`
Rebuild the ChromaDB vector store from the latest dataset.

**Response:**
```json
{ "status": "Vector store rebuilt successfully" }
```

### `GET /`
Service info and endpoint listing.

---

## Testing

### Run the full test suite
```bash
pytest tests/test_api.py -v
```

**Expected: 25 passed ✅**

Test coverage:
- `TestHealth` — health endpoint schema and status
- `TestAskDiverseQueries` — 10 different Python topic queries
- `TestEdgeCases` — invalid inputs, missing fields, boundary values
- `TestReload` — vector store rebuild
- `TestPerformance` — latency recording, sequential stability

### Manual test queries (copy-paste into Swagger or curl)

```bash
# 1. File I/O
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How do I read a CSV file in Python?"}'

# 2. Data structures
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between a list and a tuple?"}'

# 3. Error handling
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How do I handle exceptions in Python?"}'

# 4. Functional programming
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How do I use list comprehensions in Python?"}'

# 5. Metaprogramming
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What are Python decorators and how do I create one?"}'

# 6. Concurrency
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How does async await work in Python?"}'

# 7. Data science
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How do I filter rows in a pandas DataFrame?"}'

# 8. Testing
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How do I write unit tests with pytest?"}'
```

### Test results file
See `test_results/test_queries.md` for 10 live test queries with full responses and quality observations.

---

## Deploy to GitHub (Public Repo)

### Step 1 — Create `.gitignore`
Make sure this is in your project root (already included):
```
venv/
__pycache__/
*.pyc
.env
chroma_db/
*.egg-info/
.pytest_cache/
dist/
.DS_Store
```

### Step 2 — Initialize git locally
```bash
cd python-qa-assistant

git init
git add .
git commit -m "Initial commit: Python Q&A Assistant with RAG pipeline"
```

### Step 3 — Create GitHub repo
1. Go to https://github.com/new
2. Repository name: `python-qa-assistant`
3. Set to **Public** ✅
4. Do NOT check "Add README" (you already have one)
5. Click **Create repository**

### Step 4 — Push to GitHub
```bash
git remote add origin https://github.com/Amit-S-Tomar/python-qa-assistant.git
git branch -M main
git push -u origin main
```

### Step 5 — Verify on GitHub
- Go to `https://github.com/Amit-S-Tomar/python-qa-assistant`
- Confirm these files are visible: `README.md`, `app/`, `tests/`, `.env.example`, `requirements.txt`
- Confirm `.env` is NOT visible (it's in .gitignore — your API key is safe)

### Step 6 — If repo already exists and you need to update
```bash
git add .
git commit -m "Add test results and updated README"
git push origin main
```

---


## Scaling Strategy

For 100+ concurrent users:

| Layer | Current | At Scale |
|-------|---------|----------|
| **API workers** | 1 Uvicorn | 4+ workers behind Nginx (`--workers 4`) |
| **LLM calls** | Sync per request | `asyncio.gather()` for parallel Groq requests |
| **Vector store** | Local ChromaDB | Qdrant or Weaviate (persistent, clustered) |
| **Embeddings** | Computed each request | Redis cache by question hash (TTL 24h) |
| **Answers** | No cache | Redis cache for repeated questions (TTL 1h) |
| **Database** | JSON file | PostgreSQL for Q&A pairs + metadata |
| **Cost estimate** | Free | Groq paid ~$0.05/1M tokens — very cheap at scale |

---

## Tech Stack

| Component | Technology | Cost |
|-----------|-----------|------|
| LLM | Groq LLaMA 3.1 8B | Free |
| Embeddings | sentence-transformers all-MiniLM-L6-v2 | Free (local) |
| Vector Store | ChromaDB | Free (local) |
| Framework | LangChain + FastAPI | Free (open source) |
| Dataset | Stack Overflow via Kaggle | Free |

---

## License
MIT — free to use, modify, and distribute.
