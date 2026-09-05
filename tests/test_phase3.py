"""Unit and integration tests for Phase 3: Enterprise Hardening & Knowledge Augmentation.

Covers:
1. Strict SQL AST Guardrail (sqlglot parsing, whitelist verification, injection blocking)
2. Sandbox guardrail intercept and self-healing error formatting
3. Few-Shot Golden Queries RAG retrieval and prompt formatting
4. Executive Brief Report Generation (HTML & Markdown)
"""

import pytest
from unittest.mock import patch, MagicMock
from agent.guardrails import validate_sql_ast, is_safe_sql, SQLSecurityError
from agent.nodes.sandbox import sandbox_node
from agent.few_shot_retriever import (
    retrieve_golden_exemplars,
    format_golden_exemplars_prompt,
    GOLDEN_QUERIES,
)
from ui.export_report import (
    generate_html_report,
    generate_markdown_report,
    render_report_export_buttons,
)


# --- 1. SQL AST Guardrail Tests ---

def test_guardrail_allowed_queries():
    """Verify standard analytics and CTE queries pass AST validation."""
    valid_queries = [
        "SELECT SK_ID_CURR, TARGET, AMT_CREDIT FROM application_train WHERE TARGET = 1 ORDER BY AMT_CREDIT DESC LIMIT 10",
        """
        WITH bureau_summary AS (
            SELECT SK_ID_CURR, SUM(AMT_CREDIT_SUM_DEBT) as total_debt
            FROM bureau
            GROUP BY SK_ID_CURR
        )
        SELECT a.SK_ID_CURR, a.TARGET, b.total_debt
        FROM application_train a
        LEFT JOIN bureau_summary b ON a.SK_ID_CURR = b.SK_ID_CURR
        LIMIT 20
        """,
        "SELECT SK_ID_CURR FROM application_train UNION ALL SELECT SK_ID_CURR FROM bureau",
    ]
    for q in valid_queries:
        is_safe, err = is_safe_sql(q)
        assert is_safe is True, f"Expected safe query, got error: {err}"


def test_guardrail_blocks_ddl_and_dml():
    """Verify DDL, DML, and mutating statements are strictly rejected."""
    malicious_queries = [
        "DROP TABLE application_train",
        "DELETE FROM application_train WHERE TARGET = 1",
        "INSERT INTO application_train (SK_ID_CURR) VALUES (999999)",
        "UPDATE application_train SET TARGET = 0",
        "ALTER TABLE application_train ADD COLUMN hacked INT",
        "TRUNCATE TABLE bureau",
    ]
    for q in malicious_queries:
        is_safe, err = is_safe_sql(q)
        assert is_safe is False, f"Expected unsafe query to be rejected: {q}"
        with pytest.raises(SQLSecurityError):
            validate_sql_ast(q)


def test_guardrail_blocks_multi_statement_injection():
    """Verify semicolon-delimited multi-statement injection is blocked."""
    multi_stmt = "SELECT SK_ID_CURR FROM application_train; DROP TABLE bureau;"
    is_safe, err = is_safe_sql(multi_stmt)
    assert is_safe is False
    assert "Multiple SQL statements detected" in err


def test_guardrail_blocks_external_functions():
    """Verify external filesystem scanning functions like read_csv are blocked."""
    unsafe_funcs = [
        "SELECT * FROM read_csv('credentials.csv')",
        "SELECT * FROM read_parquet('data/warehouse/dump.parquet')",
        "SELECT * FROM scan_csv('system.csv')",
    ]
    for q in unsafe_funcs:
        is_safe, err = is_safe_sql(q)
        assert is_safe is False
        assert "Disallowed DuckDB function call" in err


def test_guardrail_blocks_unauthorized_tables():
    """Verify queries querying unauthorized tables or system catalogs are blocked."""
    unauthorized = [
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM credentials_table",
    ]
    for q in unauthorized:
        is_safe, err = is_safe_sql(q)
        assert is_safe is False
        assert "Disallowed table reference" in err


# --- 2. Sandbox Integration with Guardrail ---

def test_sandbox_intercepts_unsafe_sql_before_execution():
    """Verify sandbox_node catches SQLSecurityError and returns critique without touching DuckDB."""
    state = {
        "sql_draft": "DROP TABLE application_train",
        "retry_count": 0
    }
    result = sandbox_node(state)
    assert "SQL Security Policy Violation" in result["error_context"]
    assert result["retry_count"] == 1
    assert result["trace_metrics"][0]["node"] == "sandbox"
    assert result["trace_metrics"][0]["model"] == "SQLGlot AST Guardrail"


# --- 3. Few-Shot Golden Queries RAG Tests ---

def test_golden_queries_dataset():
    """Verify seed golden queries cover all core business patterns."""
    assert len(GOLDEN_QUERIES) >= 8
    techniques = [g["technique"] for g in GOLDEN_QUERIES]
    assert any("CTE Anti-Fanout" in t for t in techniques)
    assert any("Percentage aggregation" in t for t in techniques)
    assert any("Top-N entity ranking" in t for t in techniques)


def test_retrieve_golden_exemplars():
    """Verify retrieval returns top-N matching exemplars."""
    exemplars = retrieve_golden_exemplars("What is the average credit debt in bureau?", n_results=2)
    assert len(exemplars) == 2
    assert "question" in exemplars[0]
    assert "sql" in exemplars[0]
    assert "technique" in exemplars[0]


def test_format_golden_exemplars_prompt():
    """Verify prompt formatting converts exemplars into reference text."""
    sample_exemplars = [
        {
            "question": "What is the default rate by education?",
            "technique": "Percentage aggregation",
            "sql": "SELECT NAME_EDUCATION_TYPE, AVG(TARGET) FROM application_train GROUP BY 1",
            "explanation": "Rounds percentage to 2 decimal places."
        }
    ]
    prompt_text = format_golden_exemplars_prompt(sample_exemplars)
    assert "RELEVANT GOLDEN SQL PATTERNS FOR REFERENCE" in prompt_text
    assert "Target Question: What is the default rate by education?" in prompt_text
    assert "Technique: Percentage aggregation" in prompt_text


# --- 4. Executive Brief Report Generation Tests ---

def test_generate_html_report():
    """Verify HTML brief includes title, metrics, escaped query, SQL, and data table."""
    query = "Show default rate for <high risk> loans"
    summary = "Risk analysis indicates higher defaults in cash loans."
    sql = "SELECT NAME_CONTRACT_TYPE, AVG(TARGET) FROM application_train GROUP BY 1"
    df = [{"NAME_CONTRACT_TYPE": "Cash loans", "rate": 0.083}]
    trace = [{"node": "router", "model": "gemini-3.8-flash", "latency_ms": 110}]

    html_report = generate_html_report(query, summary, sql, df, trace, thread_id="test-thread-123")
    assert "<!DOCTYPE html>" in html_report
    assert "Home Credit Default Risk Analysis" in html_report
    assert "&lt;high risk&gt;" in html_report  # HTML escaped
    assert "Cash loans" in html_report
    assert "DuckDB 1.2" in html_report
    assert "AST Verified" in html_report
    assert "test-thread-123" in html_report


def test_generate_markdown_report():
    """Verify Markdown report formats sections, code fences, and data tables."""
    query = "Compare loans by contract type"
    summary = "Revolving loans default less frequently than Cash loans."
    sql = "SELECT NAME_CONTRACT_TYPE, COUNT(*) FROM application_train GROUP BY 1"
    df = [{"NAME_CONTRACT_TYPE": "Cash loans", "count": 278232}]
    trace = [{"node": "router", "model": "gemini-3.8-flash", "latency_ms": 100}]

    md_report = generate_markdown_report(query, summary, sql, df, trace, thread_id="test-thread-456")
    assert "# 🏦 Home Credit Risk Intelligence: Executive Audit Brief" in md_report
    assert "## 🎯 Business Inquiry" in md_report
    assert "## 💻 Executed DuckDB SQL (AST Guardrail Verified)" in md_report
    assert "```sql" in md_report
    assert "| Cash loans | 278232 |" in md_report


@patch("streamlit.download_button")
@patch("streamlit.expander")
@patch("streamlit.columns")
@patch("streamlit.caption")
def test_render_report_export_buttons(mock_caption, mock_columns, mock_expander, mock_download):
    """Verify render_report_export_buttons invokes download buttons."""
    mock_col1 = MagicMock()
    mock_col2 = MagicMock()
    mock_columns.return_value = (mock_col1, mock_col2)

    msg = {
        "content": "Executive Summary",
        "sql_draft": "SELECT 1",
        "final_dataframe": [{"col": 1}],
        "trace_metrics": []
    }
    render_report_export_buttons(msg, user_query="Test query", key_prefix="test")
    assert mock_expander.called
    assert mock_download.call_count == 2
