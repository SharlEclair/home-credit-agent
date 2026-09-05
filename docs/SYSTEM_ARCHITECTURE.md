# System Architecture: Self-Healing Text-to-SQL Agent

## Overview
This project is an enterprise-grade AI data analyst built for the Home Credit Default Risk dataset. It features a cyclic, self-healing LangGraph state machine, a persistent ChromaDB vector store, a FastAPI backend, and a Streamlit frontend.

## 1. Tech Stack & LLM Tiering
*   **SDK Provider:** `langchain-google-genai`
*   **Router Model:** `gemini-2.5-flash-lite` (Low latency, low cost).
*   **SQL Engine & Synthesizer:** `gemini-3.8-flash` (with `thinking_level="medium"`).
*   **Fallback Escalation Model:** `gemini-3.1-pro-preview` (with `thinking_level="high"`).
*   **Orchestration:** LangGraph (with `SqliteSaver` checkpointer at `./data/checkpoints/sessions.db`).
*   **Execution Engine:** DuckDB querying Parquet files (opened with `read_only=True` in the sandbox).
*   **Backend & Frontend:** FastAPI (SSE streams) and Streamlit.

## 2. The LangGraph State Machine
The graph must use `langgraph.graph.StateGraph` and support cyclical routing.
*   **Node 1 (Relevance & Ambiguity Router):** Uses `gemini-2.5-flash-lite`. If the user asks for an ambiguous metric, it uses LangGraph's native `interrupt()` to pause execution and ask for clarification.
*   **Node 2 (RAG Schema Retriever):** Queries the local ChromaDB to pull the top relevant column descriptions.
*   **Node 3 (SQL Generator):** Uses `gemini-3.8-flash` with `.with_structured_output()` to generate DuckDB dialect SQL based on the prompt, DDL, and any previous errors.
*   **Node 4 (Execution Sandbox):** A read-only Python function that runs the SQL against the DuckDB views.
*   **Conditional Edge (The Self-Healing Loop):** 
    *   If Node 4 succeeds -> Route to Synthesizer.
    *   If Node 4 fails -> Append error to state. If `retry_count < 2`, route back to SQL Generator (3.8-flash). If it fails twice, route to an Escalation Node (3.1-pro-preview) for one final attempt.
*   **Node 5 (Synthesizer & Auto-Stats):** A deterministic Python function inspects the DataFrame. If it contains exactly 1 categorical column (2 classes) and 1 continuous numeric column, it automatically runs a Mann-Whitney U test. Then, `gemini-3.8-flash` outputs a natural language summary and a Plotly JSON spec.

## 3. Microservice Communication
*   FastAPI exposes `POST /query` which streams LangGraph `stream_events` (version "v3") via SSE to Streamlit.
*   If `stream.interrupted` is true, FastAPI yields the pause state to the UI.
*   Streamlit calls `POST /resume` with the thread ID and user input to resume the graph.