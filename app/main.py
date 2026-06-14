"""
Python Q&A Assistant — FastAPI Application
Endpoints:
  GET  /health          — health check
  POST /ask             — ask a Python question
  POST /reload          — reload/rebuild vector store (admin)
  GET  /docs            — Swagger UI (auto-generated)
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.rag_pipeline import PythonQARAG

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Pydantic models ──────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Python programming question",
        example="How do I read a CSV file in Python?",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=10,
        description="Number of context documents to retrieve (1-10)",
    )


class SourceDoc(BaseModel):
    rank: int
    question: str
    tags: str
    source: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceDoc]
    model: str
    context_docs_used: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model: str
    vector_store: str
    documents_indexed: int
    version: str


# ── Lifespan: startup / shutdown ─────────────────────────────────────────────

rag: Optional[PythonQARAG] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag
    logger.info("Starting up — initializing RAG pipeline...")

    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY environment variable is not set")

    rag = PythonQARAG(
        groq_api_key=groq_key,
        model_name=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"),
        data_path=os.getenv("DATA_PATH", "./data/sample_qa.json"),
        top_k=int(os.getenv("TOP_K_RESULTS", "5")),
    )
    logger.info("RAG pipeline ready.")
    yield
    logger.info("Shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Python Q&A Assistant",
    description=(
        "AI-powered Python programming Q&A system for data science learners. "
        "Built with Groq (LLaMA 3.1), ChromaDB, and LangChain RAG pipeline. "
        "Dataset: Stack Overflow Python Questions & Answers."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check service health and vector store status."""
    if rag is None or rag.vectorstore is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    try:
        count = rag.vectorstore._collection.count()
    except Exception:
        count = -1

    return HealthResponse(
        status="healthy",
        model=f"groq/{os.getenv('GROQ_MODEL', 'llama-3.1-8b-instant')}",
        vector_store="chromadb",
        documents_indexed=count,
        version="1.0.0",
    )


@app.post("/ask", response_model=AskResponse, tags=["Q&A"])
async def ask_question(request: AskRequest):
    """
    Ask a Python programming question.

    The system retrieves relevant Stack Overflow Q&A pairs from the vector store
    and uses Groq's LLaMA 3.1 to generate a grounded, accurate answer.
    """
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    t0 = time.perf_counter()
    try:
        # Temporarily override top_k if provided
        original_k = rag.top_k
        if request.top_k is not None:
            rag.top_k = request.top_k

        result = rag.ask(request.question)

        rag.top_k = original_k
    except Exception as e:
        logger.error("Error processing question: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")

    latency_ms = (time.perf_counter() - t0) * 1000

    return AskResponse(
        question=result["question"],
        answer=result["answer"],
        sources=[SourceDoc(**s) for s in result["sources"]],
        model=result["model"],
        context_docs_used=result["context_docs_used"],
        latency_ms=round(latency_ms, 2),
    )


@app.post("/reload", tags=["Admin"])
async def reload_data():
    """Rebuild the vector store from the latest dataset (admin use)."""
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    try:
        result = rag.reload_data()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/", tags=["System"])
async def root():
    return {
        "service": "Python Q&A Assistant",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /health",
            "ask": "POST /ask",
            "docs": "GET /docs",
        },
    }
