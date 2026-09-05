import time
from pathlib import Path
from typing import Dict, Any, Optional
from langchain_core.runnables.config import RunnableConfig
import duckdb
from agent.state import AgentState
from agent.guardrails import validate_sql_ast, SQLSecurityError

BASE_DIR = Path(__file__).resolve().parent.parent.parent
WAREHOUSE_DIR = BASE_DIR / "data" / "warehouse"
DUCKDB_PATH = WAREHOUSE_DIR / "home_credit.duckdb"

def sandbox_node(state: AgentState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """Executes SQL against DuckDB, calculates stats on full DataFrame, and truncates for serialization."""
    start_time = time.perf_counter()
    sql = state.get("sql_draft")
    if not sql:
        latency_ms = round((time.perf_counter() - start_time) * 1000)
        return {
            "error_context": "No SQL query provided.",
            "retry_count": state.get("retry_count", 0) + 1,
            "trace_metrics": [{
                "node": "sandbox",
                "model": "DuckDB 1.2",
                "latency_ms": latency_ms
            }]
        }
        
    # Phase 3: Strict AST Guardrail Check via sqlglot
    try:
        validate_sql_ast(sql)
    except SQLSecurityError as sec_err:
        latency_ms = round((time.perf_counter() - start_time) * 1000)
        return {
            "error_context": f"SQL Security Policy Violation: {sec_err}",
            "retry_count": state.get("retry_count", 0) + 1,
            "trace_metrics": [{
                "node": "sandbox",
                "model": "SQLGlot AST Guardrail",
                "latency_ms": latency_ms
            }]
        }
        
    warehouse_abs_path = WAREHOUSE_DIR.resolve().as_posix()
    con = duckdb.connect(
        str(DUCKDB_PATH),
        read_only=True,
        config={"file_search_path": warehouse_abs_path}
    )
    
    try:
        # Fetch the entire result as a Pandas DataFrame
        df = con.execute(sql).fetchdf()
        
        if len(df) == 0:
            raise ValueError("Query executed successfully but returned 0 rows. Review the schema for exact categorical values or check your JOIN conditions.")
        
        # 1. Calculate deterministic statistical context on the FULL dataframe
        stats = {
            "row_count": len(df),
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        }
        
        if not df.empty:
            num_cols = df.select_dtypes(include=["number"]).columns
            if len(num_cols) > 0:
                stats["numeric_summary"] = df[num_cols].describe().to_dict()
                
        # 2. Truncate the dataframe to 100 rows for safe checkpointer serialization
        truncated_df = df.head(100)
        final_data = truncated_df.to_dict(orient="records")
        
        latency_ms = round((time.perf_counter() - start_time) * 1000)
        return {
            "row_count": len(df),
            "statistical_context": stats,
            "final_dataframe": final_data,
            "error_context": None,
            "trace_metrics": [{
                "node": "sandbox",
                "model": "DuckDB 1.2",
                "latency_ms": latency_ms
            }]
        }
    except Exception as e:
        latency_ms = round((time.perf_counter() - start_time) * 1000)
        return {
            "error_context": str(e),
            "retry_count": state.get("retry_count", 0) + 1,
            "trace_metrics": [{
                "node": "sandbox",
                "model": "DuckDB 1.2",
                "latency_ms": latency_ms
            }]
        }
    finally:
        con.close()
