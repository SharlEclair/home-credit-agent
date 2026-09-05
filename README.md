# Home Credit Self-Healing Text-to-SQL AI Agent

![Status: Production](https://img.shields.io/badge/status-production-brightgreen)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![DuckDB](https://img.shields.io/badge/DuckDB-Fast-yellow)
![FastAPI](https://img.shields.io/badge/FastAPI-Streaming-teal)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)

An enterprise-grade AI data analyst built for the Home Credit Default Risk dataset.

Features a cyclic self-healing LangGraph state machine, persistent DuckDB views over Parquet, ChromaDB column retrieval, FastAPI SSE streaming, and a reactive Streamlit UI.

## Architecture

The system utilizes a Tri-Model hierarchy with an autonomous Chain-of-Thought Validator to guarantee semantic correctness, prevent hallucinations, and provide resilient self-healing.

```mermaid
graph TD
    A([User Query]) --> B[Router Node<br/>gemini-3.5-flash-lite]
    B -- Ambiguous --> C([Human-in-the-Loop Interrupt])
    C -- Clarified --> B
    B -- Analytical --> D[Schema Retriever Node<br/>ChromaDB]
    D --> E[SQL Generator Node<br/>gemini-3.8-flash]
    E --> F[Sandbox Node<br/>DuckDB Execution]
    F -- Syntax Error & Retry < Max --> E
    F -- Syntax Error & Retry == Max --> G[Fallback SQL Node<br/>gemini-3.1-pro-preview]
    G --> F
    F -- Execution Success --> V{Validator Node<br/>gemini-3.5-flash-lite<br/>Chain-of-Thought}
    V -- Semantic Error & Retry < Max --> E
    V -- Semantic Error & Retry == Max --> G
    V -- Validated --> H[Synthesizer Node<br/>Plotly JSON + Summary]
    H --> I([Output])
```

## Empirical Benchmarks

Evaluated against `evals/benchmark_queries.json` using execution accuracy (EX) against DuckDB ground-truth dataframes:

| ID | Category | Mode A (Zero-Shot) | Mode B (Self-Healing) | Retries |
|:---|:---|:---:|:---:|:---:|
| **query_01** | Aggregation | PASS | PASS | 0 |
| **query_02** | Filtering | PASS | PASS | 0 |
| **query_03** | Calculation | PASS | PASS | 0 |
| **query_04** | Top-N | FAIL | PASS | 1 |
| **query_05** | Join | PASS | PASS | 0 |
| **query_06** | Join & Filtering | PASS | PASS | 0 |
| **query_07** | Join | PASS | PASS | 0 |
| **query_08** | Join & Aggregation | PASS | PASS | 0 |
| **query_09** | Complex Multi-Join | PASS | PASS | 0 |
| **query_10** | Subquery & Rate Calculation | PASS | PASS | 0 |
| **Overall** | **Benchmark Accuracy** | **90.0% (9/10)** | **100.0% (10/10)** | **+10.0% Healing Delta** |

*Run the benchmark locally:*
```bash
uv run python evals/run_evals.py
```

## Quickstart with Docker Compose 🐳

Launch the entire platform (FastAPI backend + Streamlit frontend with persistent DuckDB volumes) in one command:

```bash
# 1. Configure your API credentials
cp .env.example .env
# Set your GEMINI_API_KEY in .env

# 2. Build and launch services
docker compose up --build
```
Access the application:
- **Streamlit UI**: `http://localhost:8501`
- **FastAPI SSE Gateway**: `http://localhost:8000`
- **API Health Diagnostics**: `http://localhost:8000/health`

---

## Local Quickstart (without Docker)

### 1. Prerequisites & Environment
Ensure you have `uv` installed and are running Python 3.11+. Configure your API credentials:
```bash
cp .env.example .env
# Set your GEMINI_API_KEY in .env
```

### 2. Ingest Data
Initialize the workspace, sample the dataset into ZSTD Parquet files, and build the ChromaDB vector index.
```bash
uv run python scripts/ingest_data.py
```

### 3. Start the Backend API
Spin up the FastAPI server, exposing the Server-Sent Events (SSE) `/query` and `/resume` streaming endpoints.
```bash
uv run uvicorn api.main:app --port 8000
```

### 4. Launch the Streamlit Frontend
In a new terminal, start the UI.
```bash
uv run streamlit run ui/app.py --server.port 8501
```

## Testing Suite
Run the mocked, zero-latency unit tests:
```bash
uv run pytest tests/
```
