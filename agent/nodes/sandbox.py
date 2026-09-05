from pathlib import Path
from typing import Dict, Any
import duckdb
from agent.state import AgentState

BASE_DIR = Path(__file__).resolve().parent.parent.parent
WAREHOUSE_DIR = BASE_DIR / "data" / "warehouse"
DUCKDB_PATH = WAREHOUSE_DIR / "home_credit.duckdb"

def sandbox_node(state: AgentState) -> Dict[str, Any]:
    """Executes SQL against DuckDB, calculates stats on full DataFrame, and truncates for serialization."""
    sql = state.get("sql_draft")
    if not sql:
        return {"error_context": "No SQL query provided.", "retry_count": state.get("retry_count", 0) + 1}
        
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
        
        return {
            "row_count": len(df),
            "statistical_context": stats,
            "final_dataframe": final_data,
            "error_context": None
        }
    except Exception as e:
        return {
            "error_context": str(e),
            "retry_count": state.get("retry_count", 0) + 1
        }
    finally:
        con.close()
