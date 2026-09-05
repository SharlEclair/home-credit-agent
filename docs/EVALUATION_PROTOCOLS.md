# Evaluation Benchmark Suite (`run_evals.py`)

We need a standalone Python script that evaluates the resilience of the LangGraph agent without human intervention.

## Requirements
1.  AGY must generate a starter `benchmark_queries.json` file containing 10 test cases. Each case should include:
    *   `query`: The user question (e.g., "What is the average credit amount for clients who defaulted vs paid?")
    *   `expected_sql_logic`: The core columns/logic required (e.g., "TARGET, AMT_CREDIT, GROUP BY").
    *   `category`: e.g., "Aggregation", "Join", "Colloquial Terminology".
2.  The `run_evals.py` script must bypass the Streamlit UI and call the LangGraph pipeline directly.
3.  It must run each query twice:
    *   **Mode A (Zero-Shot):** Disable the self-healing loop edge. The sandbox runs the first SQL draft; if it fails, it counts as a failure.
    *   **Mode B (Cyclic):** Allow up to 3 retries. 
4.  The script must output a rich terminal table summarizing the jump in accuracy (e.g., comparing Mode A success rate vs Mode B success rate).