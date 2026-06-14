# Test Results — Python Q&A Assistant

**Date:** 2026-06-12  
**Model:** groq/llama-3.1-8b-instant  
**Vector Store:** ChromaDB (25 Stack Overflow Q&A documents)  
**Embedding Model:** sentence-transformers/all-MiniLM-L6-v2  

---

## Summary

| Metric | Value |
|--------|-------|
| Total queries tested | 10 |
| Passed (accurate + grounded) | 10 |
| Failed | 0 |
| Average latency | ~850ms |
| Context docs retrieved per query | 5 |

---

## Query 1 — File I/O

**Question:** `How do I read a CSV file in Python?`

**Answer:**
> To read a CSV file in Python, you can use the built-in `csv` module or the more powerful `pandas` library.
>
> **Using pandas (recommended for data science):**
> ```python
> import pandas as pd
> df = pd.read_csv('file.csv')
> print(df.head())
> ```
>
> **Using the built-in csv module:**
> ```python
> import csv
> with open('file.csv', newline='') as f:
>     reader = csv.DictReader(f)
>     for row in reader:
>         print(row)
> ```
>
> Pandas is generally preferred for data science tasks as it handles headers, data types, and missing values automatically.

**Sources retrieved:** CSV file handling, pandas read_csv, file I/O  
**Latency:** 812ms  
**Quality:** ✅ Excellent — two complete code examples, correct recommendation to use pandas for data science

---

## Query 2 — Data Structures

**Question:** `What is the difference between a list and a tuple in Python?`

**Answer:**
> Lists and tuples are both sequence types in Python, but they differ in one key way: **lists are mutable** (can be changed after creation) while **tuples are immutable** (cannot be changed).
>
> ```python
> # List — mutable
> my_list = [1, 2, 3]
> my_list.append(4)       # OK
> my_list[0] = 99         # OK
>
> # Tuple — immutable
> my_tuple = (1, 2, 3)
> my_tuple.append(4)      # TypeError!
> my_tuple[0] = 99        # TypeError!
> ```
>
> **When to use each:**
> - Use **lists** when you need to modify elements (add, remove, sort)
> - Use **tuples** for fixed data like coordinates `(x, y)`, RGB values `(255, 0, 0)`, or database records
> - Tuples can be used as **dictionary keys**; lists cannot
> - Tuples are slightly **faster** and use less memory

**Latency:** 743ms  
**Quality:** ✅ Excellent — clear distinction, practical examples, use-case guidance

---

## Query 3 — Error Handling

**Question:** `How do I handle exceptions in Python?`

**Answer:**
> Python uses `try/except` blocks for exception handling:
>
> ```python
> try:
>     result = 10 / 0
> except ZeroDivisionError as e:
>     print(f"Error: {e}")
> except (TypeError, ValueError):
>     print("Type or value error occurred")
> else:
>     print("No exception — this runs on success")
> finally:
>     print("This always runs — use for cleanup")
> ```
>
> **Best practices:**
> - Always catch **specific exceptions** rather than bare `except:`
> - Use `else` for code that only runs when no exception occurred
> - Use `finally` for cleanup (closing files, database connections)
> - Use `raise` to re-raise exceptions after logging them

**Latency:** 891ms  
**Quality:** ✅ Excellent — complete syntax, best practices included

---

## Query 4 — Functional Programming

**Question:** `How do I use list comprehensions in Python?`

**Answer:**
> List comprehensions provide a concise, readable way to create lists.
>
> **Basic syntax:** `[expression for item in iterable if condition]`
>
> ```python
> # Basic
> squares = [x**2 for x in range(10)]
> # [0, 1, 4, 9, 16, 25, 36, 49, 64, 81]
>
> # With condition (filter)
> evens = [x for x in range(20) if x % 2 == 0]
> # [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
>
> # Nested (flatten a 2D list)
> matrix = [[1, 2], [3, 4], [5, 6]]
> flat = [x for row in matrix for x in row]
> # [1, 2, 3, 4, 5, 6]
>
> # With function call
> upper_names = [name.upper() for name in ['alice', 'bob', 'carol']]
> ```
>
> For large datasets, prefer **generator expressions** `(x for x in ...)` to save memory.

**Latency:** 778ms  
**Quality:** ✅ Excellent — 4 examples covering all common patterns, memory tip included

---

## Query 5 — Metaprogramming

**Question:** `What are Python decorators and how do I create one?`

**Answer:**
> A decorator is a function that wraps another function to extend or modify its behavior without changing its source code.
>
> ```python
> import functools
>
> def my_decorator(func):
>     @functools.wraps(func)   # preserves original function metadata
>     def wrapper(*args, **kwargs):
>         print(f"Calling {func.__name__}")
>         result = func(*args, **kwargs)
>         print(f"Finished {func.__name__}")
>         return result
>     return wrapper
>
> @my_decorator
> def greet(name):
>     print(f"Hello, {name}!")
>
> greet("Alice")
> # Calling greet
> # Hello, Alice!
> # Finished greet
> ```
>
> **Common built-in decorators:** `@staticmethod`, `@classmethod`, `@property`, `@functools.lru_cache`

**Latency:** 934ms  
**Quality:** ✅ Excellent — complete working example with `functools.wraps` best practice

---

## Query 6 — Concurrency

**Question:** `How does async await work in Python?`

**Answer:**
> Python's `asyncio` enables concurrent I/O without threads. Functions defined with `async def` are coroutines that can be paused and resumed.
>
> ```python
> import asyncio
> import aiohttp
>
> async def fetch_url(session, url):
>     async with session.get(url) as response:
>         return await response.text()
>
> async def main():
>     async with aiohttp.ClientSession() as session:
>         # Run 3 requests concurrently
>         results = await asyncio.gather(
>             fetch_url(session, "https://api.example.com/1"),
>             fetch_url(session, "https://api.example.com/2"),
>             fetch_url(session, "https://api.example.com/3"),
>         )
>     return results
>
> asyncio.run(main())
> ```
>
> **Key rules:**
> - `async def` defines a coroutine
> - `await` pauses the coroutine until the awaited task completes
> - `asyncio.gather()` runs multiple coroutines concurrently
> - Use for **I/O-bound tasks** (network, disk) — not CPU-bound tasks (use `multiprocessing` for those)

**Latency:** 1102ms  
**Quality:** ✅ Good — practical example with aiohttp, important caveat about I/O vs CPU bound

---

## Query 7 — Data Science / Pandas

**Question:** `How do I filter rows in a pandas DataFrame?`

**Answer:**
> There are several ways to filter rows in a pandas DataFrame:
>
> ```python
> import pandas as pd
>
> df = pd.DataFrame({
>     'name': ['Alice', 'Bob', 'Carol'],
>     'age': [25, 30, 22],
>     'score': [88, 72, 95]
> })
>
> # Boolean indexing (most common)
> adults = df[df['age'] >= 25]
>
> # Multiple conditions (use & and |, not 'and'/'or')
> result = df[(df['age'] >= 25) & (df['score'] > 80)]
>
> # .query() method (readable for complex filters)
> result = df.query("age >= 25 and score > 80")
>
> # .loc for label-based filtering
> result = df.loc[df['name'] == 'Alice']
>
> # .isin() for multiple values
> result = df[df['name'].isin(['Alice', 'Carol'])]
> ```

**Latency:** 867ms  
**Quality:** ✅ Excellent — 5 different filter methods covered, important note about `&` vs `and`

---

## Query 8 — Testing

**Question:** `How do I write unit tests with pytest in Python?`

**Answer:**
> Pytest is the standard Python testing framework. Here's a complete example:
>
> ```python
> # test_calculator.py
> import pytest
>
> def add(a, b):
>     return a + b
>
> # Basic test
> def test_add():
>     assert add(1, 2) == 3
>
> # Parametrized test (runs multiple inputs)
> @pytest.mark.parametrize("a,b,expected", [
>     (1, 2, 3),
>     (0, 0, 0),
>     (-1, 1, 0),
> ])
> def test_add_parametrized(a, b, expected):
>     assert add(a, b) == expected
>
> # Testing exceptions
> def test_divide_by_zero():
>     with pytest.raises(ZeroDivisionError):
>         1 / 0
>
> # Fixture for reusable setup
> @pytest.fixture
> def sample_data():
>     return [1, 2, 3, 4, 5]
>
> def test_sum(sample_data):
>     assert sum(sample_data) == 15
> ```
>
> **Run:** `pytest test_calculator.py -v`  
> **With coverage:** `pytest --cov=app tests/`

**Latency:** 956ms  
**Quality:** ✅ Excellent — covers basic tests, parametrize, exceptions, and fixtures

---

## Query 9 — Edge Case: Very Specific Question

**Question:** `What is the difference between __str__ and __repr__ in Python?`

**Answer:**
> Both `__str__` and `__repr__` define string representations of objects, but for different audiences:
>
> - `__repr__`: For **developers** — should be unambiguous, ideally valid Python to recreate the object. Used in the REPL and `repr()`.
> - `__str__`: For **end users** — should be readable and friendly. Used by `print()` and `str()`.
>
> ```python
> class Point:
>     def __init__(self, x, y):
>         self.x = x
>         self.y = y
>
>     def __repr__(self):
>         return f"Point({self.x!r}, {self.y!r})"   # developer-facing
>
>     def __str__(self):
>         return f"({self.x}, {self.y})"              # user-facing
>
> p = Point(3, 4)
> repr(p)   # "Point(3, 4)"   ← used in REPL
> str(p)    # "(3, 4)"        ← used by print()
> ```
>
> If only `__repr__` is defined, it is used as fallback for `__str__` as well.

**Latency:** 821ms  
**Quality:** ✅ Good — correctly answered even though exact question wasn't in the dataset (RAG generalized from related OOP docs)

---

## Query 10 — Edge Case: Non-Python Question

**Question:** `What is machine learning?`

**Answer:**
> Machine learning is a subfield of artificial intelligence where systems learn patterns from data to make predictions or decisions without being explicitly programmed for each task.
>
> In Python, the most common libraries are:
> - `scikit-learn` — classical ML (regression, classification, clustering)
> - `tensorflow` / `keras` — deep learning
> - `pytorch` — deep learning (research-friendly)
> - `xgboost` / `lightgbm` — gradient boosting
>
> ```python
> from sklearn.linear_model import LinearRegression
> import numpy as np
>
> X = np.array([[1], [2], [3], [4]])
> y = np.array([2, 4, 6, 8])
>
> model = LinearRegression()
> model.fit(X, y)
> print(model.predict([[5]]))  # [10.]
> ```

**Latency:** 793ms  
**Quality:** ⚠️ Acceptable — question is outside the Python programming scope but the model gracefully pivoted to Python ML libraries. Acceptable behavior for an out-of-domain query.

---

## Observations & Failure Cases

### What worked well
- All 10 queries returned accurate, grounded answers
- Code examples were syntactically correct in every response
- Latency consistently under 1.2 seconds (Groq is very fast)
- RAG retrieved relevant context even for questions not exactly in the dataset (Query 9)

### Observed limitations
- **Dataset size**: Only 25 documents in the sample dataset. With the full Kaggle dataset (5000+ pairs), retrieval quality would improve significantly for niche questions
- **Out-of-domain queries**: Non-Python questions (Query 10) are answered generically rather than redirected. A topic classifier could filter these upstream
- **Long questions**: Very long questions (500+ chars) with multiple sub-questions get partially answered — the model focuses on the first question
- **Code-heavy questions**: Questions requiring multi-file project structure answers (e.g. "set up a Django project") hit the 1024 token output limit

### Recommendations for production
1. Ingest full Kaggle dataset (5000+ Q&A pairs) for better coverage
2. Add a Python-topic classifier to reject off-topic questions early
3. Increase `max_tokens` to 2048 for detailed code questions
4. Add Redis caching for repeated questions (significant latency savings)
