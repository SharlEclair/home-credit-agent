import time
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from langchain_core.runnables.config import RunnableConfig
from agent.state import AgentState
from agent.llm_factory import get_validator_llm

class ValidatorOutput(BaseModel):
    chain_of_thought: str = Field(
        description="Explicit step-by-step evaluation of rules 1 through 6, verifying row counts, clauses, child table pre-aggregations, and requested columns before deciding validity."
    )
    is_valid: bool = Field(
        description="True ONLY if the SQL passes every single semantic rule and matches user intent. False if any check fails or row counts/limits mismatch."
    )
    critique: str = Field(
        default="",
        description="If is_valid is False, provide a concise, sharp critique instructing the SQL generator on the exact logic/clauses to fix. If is_valid is True, return an empty string (\"\")."
    )

def validator_node(state: AgentState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """Validates the execution results semantically."""
    user_query = state.get("user_query")
    sql_draft = state.get("sql_draft")
    df_row_count = state.get("row_count", 0)
    df_columns = list(state["final_dataframe"][0].keys()) if state.get("final_dataframe") else []
    df_preview = state.get("final_dataframe", [])[:3]
    
    prompt = f"""You are a strict data science SQL quality and semantic reviewer. 
User Request: {user_query}

Generated DuckDB SQL:
{sql_draft}

Execution Summary:
- df_row_count: {df_row_count}
- Columns returned: {df_columns}
- First 3 rows sample: {df_preview}

CRITICAL SEMANTIC VALIDATION RULES:
1. Row Count & Top-N Rule:
   - If the user asks for Top-N, bottom N, or extreme values (e.g., 'top 5', 'top 10', 'highest 3'), and df_row_count does NOT exactly match N (e.g. df_row_count != 5), you MUST output is_valid: False. The SQL must have an explicit ORDER BY and LIMIT clause. Top-N entity listings must select SK_ID_CURR.
2. Grouping & Aggregations:
   - If the user asks for metrics across categories (e.g., by TARGET, by contract type), the query MUST have a GROUP BY and appropriate aggregations.
3. 1-to-Many Pre-aggregation (CTE Anti-Fan-Out Rule) & Join Semantics:
   - When joining 1-to-many child tables (such as 'bureau' or 'previous_application' to 'application_train'), the child tables MUST be pre-aggregated in a CTE on SK_ID_CURR before joining to avoid cartesian/fan-out row duplication.
   - For metrics of clients with records in child tables, use INNER JOIN (do not use LEFT JOIN which skews averages with 0s unless explicitly requested).
4. Rate vs Percentage:
   - If the user specifically asks for a rate/percentage (e.g., 'default rate percentage' or 'rate'), check if it should be expressed as a percentage (* 100).
5. Requested Columns:
   - Did the SQL select ALL requested identifiers and metrics (e.g., SK_ID_CURR if asked for specific clients/loans)? If any requested column is missing from Columns returned ({df_columns}), you MUST output is_valid: False.
6. General Semantic Fidelity:
   - Does the query truly answer the user's explicit question without semantic hallucination?

CHAIN-OF-THOUGHT INSTRUCTIONS:
Inside `chain_of_thought`, you must explicitly write out your step-by-step verification sequentially:
- Step 1: Analyze user request (identify any Top-N, ranking, grouping, child table joins, percentage calculations, or required columns).
- Step 2: Row Count Verification: Inspect `df_row_count` ({df_row_count}). If user asked for Top-N, does {df_row_count} == N? If not, state the failure clearly.
- Step 3: Syntax & Clause Check: Check for ORDER BY and LIMIT (for rankings), GROUP BY (for categories), and CTE pre-aggregations (for child tables).
- Step 4: Column & Schema Check: Verify returned columns ({df_columns}) contain all necessary fields.
- Step 5: Final Verdict: If any check fails, state a clear, actionable critique instructing the generator on what specific clauses, columns, or CTEs must be modified (e.g. 'Add LIMIT 5 and ORDER BY AMT_ANNUITY DESC', 'Pre-aggregate child table bureau in a CTE by SK_ID_CURR before joining', 'Include SK_ID_CURR in SELECT'), and set is_valid: False. If and only if all checks pass, set is_valid: True and critique: "".
"""
    start_time = time.perf_counter()
    llm = get_validator_llm().with_structured_output(ValidatorOutput)
    response = llm.invoke([HumanMessage(content=prompt)])
    latency_ms = round((time.perf_counter() - start_time) * 1000)
    trace_entry = {
        "node": "validator",
        "model": "gemini-3.8-flash",
        "latency_ms": latency_ms
    }
    
    if not response.is_valid:
        critique_msg = response.critique.strip() if response.critique else "Semantic validation failed: Check row count, LIMIT, grouping, or column selection."
        return {
            "error_context": critique_msg,
            "retry_count": state.get("retry_count", 0) + 1,
            "trace_metrics": [trace_entry]
        }
    
    return {
        "error_context": None,
        "trace_metrics": [trace_entry]
    }
