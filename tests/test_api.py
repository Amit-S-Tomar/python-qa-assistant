"""
API Test Suite — Python Q&A Assistant
Tests 10+ diverse Python queries + edge cases + health checks.
Run with: pytest tests/test_api.py -v
"""

import json
import os
import time
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# ── Mock the RAG pipeline so tests don't need GROQ_API_KEY or GPU ────────────

MOCK_ANSWER = (
    "Here is a clear Python answer with code example:\n\n"
    "```python\n# example code\nprint('Hello, World!')\n```\n\n"
    "This demonstrates the concept effectively."
)

MOCK_RAG_RESULT = {
    "question": "test question",
    "answer": MOCK_ANSWER,
    "sources": [
        {
            "rank": 1,
            "question": "Related SO question",
            "tags": "python, example",
            "source": "stackoverflow",
        }
    ],
    "model": "groq/llama-3.1-8b-instant",
    "context_docs_used": 3,
}


@pytest.fixture(scope="module")
def client():
    """Create test client with mocked RAG pipeline."""
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-key-mock"}):
        with patch("app.main.PythonQARAG") as MockRAG:
            mock_instance = MagicMock()
            mock_instance.vectorstore = MagicMock()
            mock_instance.vectorstore._collection.count.return_value = 25
            mock_instance.top_k = 5

            def mock_ask(question):
                result = dict(MOCK_RAG_RESULT)
                result["question"] = question
                return result

            mock_instance.ask.side_effect = mock_ask
            mock_instance.reload_data.return_value = {"status": "Vector store rebuilt successfully"}
            MockRAG.return_value = mock_instance

            from app.main import app
            with TestClient(app) as c:
                yield c


# ── Health endpoint tests ────────────────────────────────────────────────────

class TestHealth:
    def test_health_returns_200(self, client):
        """GET /health should return 200."""
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_schema(self, client):
        """Health response must include required fields."""
        resp = client.get("/health")
        data = resp.json()
        assert data["status"] == "healthy"
        assert "model" in data
        assert "vector_store" in data
        assert "documents_indexed" in data
        assert data["documents_indexed"] == 25

    def test_root_endpoint(self, client):
        """GET / should return service info."""
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert "Python Q&A Assistant" in data["service"]


# ── Ask endpoint — diverse Python queries ────────────────────────────────────

class TestAskDiverseQueries:
    """
    10 diverse Python-related test queries covering different topic areas.
    Each test verifies: status 200, answer present, sources list, latency field.
    """

    def _assert_valid_response(self, resp):
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
        data = resp.json()
        assert "answer" in data
        assert len(data["answer"]) > 10, "Answer too short"
        assert isinstance(data["sources"], list)
        assert "latency_ms" in data
        assert data["latency_ms"] >= 0
        assert "model" in data
        return data

    def test_q1_csv_reading(self, client):
        """Topic: file I/O — reading CSV files."""
        resp = client.post("/ask", json={"question": "How do I read a CSV file in Python?"})
        data = self._assert_valid_response(resp)
        assert data["question"] == "How do I read a CSV file in Python?"

    def test_q2_list_vs_tuple(self, client):
        """Topic: data structures — list vs tuple."""
        resp = client.post("/ask", json={"question": "What is the difference between a list and a tuple?"})
        self._assert_valid_response(resp)

    def test_q3_exception_handling(self, client):
        """Topic: error handling — try/except."""
        resp = client.post("/ask", json={"question": "How do I handle exceptions in Python properly?"})
        self._assert_valid_response(resp)

    def test_q4_list_comprehensions(self, client):
        """Topic: functional programming — list comprehensions."""
        resp = client.post("/ask", json={"question": "Explain list comprehensions in Python with examples"})
        self._assert_valid_response(resp)

    def test_q5_decorators(self, client):
        """Topic: metaprogramming — decorators."""
        resp = client.post("/ask", json={"question": "What is a Python decorator and how do I create one?"})
        self._assert_valid_response(resp)

    def test_q6_async_await(self, client):
        """Topic: concurrency — async/await."""
        resp = client.post("/ask", json={"question": "How does async/await work in Python?"})
        self._assert_valid_response(resp)

    def test_q7_pandas_dataframe(self, client):
        """Topic: data science — pandas."""
        resp = client.post("/ask", json={"question": "How do I filter rows in a pandas DataFrame?"})
        self._assert_valid_response(resp)

    def test_q8_generators(self, client):
        """Topic: memory efficiency — generators."""
        resp = client.post("/ask", json={"question": "What are Python generators and when should I use them?"})
        self._assert_valid_response(resp)

    def test_q9_type_hints(self, client):
        """Topic: typing — type hints."""
        resp = client.post("/ask", json={"question": "How do I use type hints in Python functions?"})
        self._assert_valid_response(resp)

    def test_q10_unit_testing(self, client):
        """Topic: testing — pytest."""
        resp = client.post("/ask", json={"question": "How do I write unit tests with pytest in Python?"})
        self._assert_valid_response(resp)


# ── Ask endpoint — edge cases ────────────────────────────────────────────────

class TestEdgeCases:
    def test_question_too_short(self, client):
        """Question under 5 chars should return 422."""
        resp = client.post("/ask", json={"question": "hi"})
        assert resp.status_code == 422

    def test_question_too_long(self, client):
        """Question over 1000 chars should return 422."""
        resp = client.post("/ask", json={"question": "x" * 1001})
        assert resp.status_code == 422

    def test_missing_question_field(self, client):
        """Request without question field should return 422."""
        resp = client.post("/ask", json={})
        assert resp.status_code == 422

    def test_custom_top_k(self, client):
        """top_k parameter should be respected."""
        resp = client.post("/ask", json={"question": "How do I use numpy?", "top_k": 3})
        assert resp.status_code == 200

    def test_top_k_out_of_range(self, client):
        """top_k=0 should return 422."""
        resp = client.post("/ask", json={"question": "What are generators?", "top_k": 0})
        assert resp.status_code == 422

    def test_top_k_max_boundary(self, client):
        """top_k=10 (max) should be accepted."""
        resp = client.post("/ask", json={"question": "What are generators?", "top_k": 10})
        assert resp.status_code == 200

    def test_non_python_question_still_answered(self, client):
        """Non-Python question gets answered (model handles gracefully)."""
        resp = client.post("/ask", json={"question": "What is the capital of France?"})
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["answer"]) > 5

    def test_code_question_with_backticks(self, client):
        """Question containing code/backticks should work fine."""
        resp = client.post("/ask", json={"question": "What does `enumerate()` do in Python?"})
        assert resp.status_code == 200

    def test_response_structure_complete(self, client):
        """Verify all response fields are present and correctly typed."""
        resp = client.post("/ask", json={"question": "How do I use zip() in Python?"})
        data = resp.json()
        assert isinstance(data["question"], str)
        assert isinstance(data["answer"], str)
        assert isinstance(data["sources"], list)
        assert isinstance(data["model"], str)
        assert isinstance(data["context_docs_used"], int)
        assert isinstance(data["latency_ms"], float)


# ── Reload endpoint ──────────────────────────────────────────────────────────

class TestReload:
    def test_reload_returns_success(self, client):
        """POST /reload should return success status."""
        resp = client.post("/reload")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data


# ── Performance check ────────────────────────────────────────────────────────

class TestPerformance:
    def test_response_time_recorded(self, client):
        """latency_ms field should capture realistic response time."""
        resp = client.post("/ask", json={"question": "How do I use defaultdict in Python?"})
        data = resp.json()
        # latency_ms must be non-negative
        assert data["latency_ms"] >= 0

    def test_multiple_requests_stable(self, client):
        """Five sequential requests should all return 200."""
        questions = [
            "What is a lambda function?",
            "How do I use enumerate?",
            "What is list slicing?",
            "How do I copy a dictionary?",
            "What is the walrus operator?",
        ]
        for q in questions:
            resp = client.post("/ask", json={"question": q})
            assert resp.status_code == 200, f"Failed for question: {q}"
