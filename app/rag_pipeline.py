"""
RAG Pipeline for Python Q&A Assistant
Uses Groq (free LLM) + ChromaDB (local vector store) + sentence-transformers (free embeddings)
"""

import json
import os
import logging
from pathlib import Path
from typing import Optional

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are an expert Python programming assistant helping data science learners.
You answer Python questions accurately and concisely using the provided context from Stack Overflow.

Guidelines:
- Always base your answer on the provided context
- Include code examples where relevant
- Mention edge cases or common pitfalls when important
- If the context doesn't cover the question, say so clearly and provide a general best-practice answer
- Keep answers focused and practical
"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", """Context from Stack Overflow Q&A:
{context}

Question: {question}

Provide a clear, accurate answer. Include code examples if helpful.""")
])


class PythonQARAG:
    """RAG pipeline for Python Q&A using Groq + ChromaDB."""

    def __init__(
        self,
        groq_api_key: str,
        model_name: str = "llama-3.1-8b-instant",
        embedding_model: str = "all-MiniLM-L6-v2",
        chroma_persist_dir: str = "./chroma_db",
        data_path: str = "./data/sample_qa.json",
        top_k: int = 5,
    ):
        self.top_k = top_k
        self.data_path = data_path
        self.chroma_persist_dir = chroma_persist_dir

        logger.info("Initializing embeddings model: %s", embedding_model)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        logger.info("Initializing Groq LLM: %s", model_name)
        self.llm = ChatGroq(
            api_key=groq_api_key,
            model_name=model_name,
            temperature=0.1,
            max_tokens=1024,
        )

        self.chain = ANSWER_PROMPT | self.llm | StrOutputParser()

        self.vectorstore: Optional[Chroma] = None
        self._initialize_vectorstore()

    def _load_documents(self) -> list[Document]:
        """Load Q&A pairs from JSON and convert to LangChain Documents."""
        data_file = Path(self.data_path)
        if not data_file.exists():
            raise FileNotFoundError(f"Dataset not found at {self.data_path}")

        with open(data_file) as f:
            qa_pairs = json.load(f)

        documents = []
        for item in qa_pairs:
            # Combine Q+A so retrieval finds relevant docs for any phrasing
            content = (
                f"Question: {item['question']}\n\n"
                f"Answer: {item['answer']}\n\n"
                f"Tags: {', '.join(item.get('tags', []))}"
            )
            doc = Document(
                page_content=content,
                metadata={
                    "id": item["id"],
                    "question": item["question"],
                    "tags": ", ".join(item.get("tags", [])),
                    "source": "stackoverflow",
                },
            )
            documents.append(doc)

        logger.info("Loaded %d Q&A documents", len(documents))
        return documents

    def _initialize_vectorstore(self):
        """Load or build the ChromaDB vector store."""
        persist_path = Path(self.chroma_persist_dir)

        if persist_path.exists() and any(persist_path.iterdir()):
            logger.info("Loading existing vector store from %s", self.chroma_persist_dir)
            self.vectorstore = Chroma(
                persist_directory=self.chroma_persist_dir,
                embedding_function=self.embeddings,
                collection_name="python_qa",
            )
        else:
            logger.info("Building vector store from dataset...")
            documents = self._load_documents()
            self.vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.chroma_persist_dir,
                collection_name="python_qa",
            )
            logger.info("Vector store built and persisted at %s", self.chroma_persist_dir)

    def retrieve(self, question: str) -> list[Document]:
        """Retrieve top-k relevant documents for a question."""
        if self.vectorstore is None:
            raise RuntimeError("Vector store not initialized")
        docs = self.vectorstore.similarity_search(question, k=self.top_k)
        return docs

    def ask(self, question: str) -> dict:
        """
        Full RAG pipeline: retrieve context, then generate answer.
        Returns dict with answer, sources, and retrieved context snippets.
        """
        docs = self.retrieve(question)

        context_parts = []
        sources = []
        for i, doc in enumerate(docs, 1):
            context_parts.append(f"[{i}] {doc.page_content}")
            sources.append({
                "rank": i,
                "question": doc.metadata.get("question", ""),
                "tags": doc.metadata.get("tags", ""),
                "source": doc.metadata.get("source", "stackoverflow"),
            })

        context = "\n\n---\n\n".join(context_parts)

        answer = self.chain.invoke({"context": context, "question": question})

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "model": "groq/llama-3.1-8b-instant",
            "context_docs_used": len(docs),
        }

    def reload_data(self):
        """Force rebuild of the vector store (useful after data updates)."""
        import shutil
        persist_path = Path(self.chroma_persist_dir)
        if persist_path.exists():
            shutil.rmtree(persist_path)
        self.vectorstore = None
        self._initialize_vectorstore()
        return {"status": "Vector store rebuilt successfully"}
