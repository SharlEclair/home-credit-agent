import time
from typing import Dict, Any, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables.config import RunnableConfig
from agent.state import AgentState, SqlGeneratorOutput
from agent.llm_factory import get_synthesizer_llm

FALLBACK_SQL_PROMPT = """You are an expert Data Engineer acting as the final escalation node for a failing SQL query.
The standard SQL engine has failed repeatedly to generate a working DuckDB query for the Home Credit Default Risk database.

Here are the retrieved table schemas:
{schemas}

Guidelines:
1. Carefully analyze the previous errors to understand what is wrong with the SQL.
2. ONLY generate valid DuckDB SQL syntax.
3. The dataset has 3 main tables: `application_train`, `bureau`, and `previous_application`. They all join on `SK_ID_CURR`.
4. If joining tables, ALWAYS pre-aggregate the child tables at the `SK_ID_CURR` level BEFORE joining.
5. Apply an `ORDER BY` clause to final results for determinism.
6. Return only raw SQL text without markdown code block syntax.
"""

def fallback_sql_generator_node(state: AgentState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """Provides a final escalation attempt at generating a valid SQL query using the 3.1 Pro model."""
    start_time = time.perf_counter()
    llm = get_synthesizer_llm().with_structured_output(SqlGeneratorOutput)
    
    error_context = ""
    if state.get("error_context"):
        error_context = f"\n\n[CRITICAL FAILURE] The previous query failed with this error:\n{state['error_context']}\n\nThe failing SQL was:\n{state.get('sql_draft')}\n\nPlease generate a completely corrected SQL query."
        
    messages = [
        SystemMessage(content=FALLBACK_SQL_PROMPT.format(schemas=state["table_schemas"])),
        HumanMessage(content=state["user_query"] + error_context)
    ]
    
    result: SqlGeneratorOutput = llm.invoke(messages)
    
    sql = result.sql_draft.strip()
    if sql.startswith("```sql"):
        sql = sql[6:]
    if sql.endswith("```"):
        sql = sql[:-3]
    sql = sql.strip()
    
    latency_ms = round((time.perf_counter() - start_time) * 1000)
    return {
        "sql_draft": sql,
        "sql_draft_history": [sql],
        "trace_metrics": [{
            "node": "fallback_sql_generator",
            "model": "gemini-3.1-pro",
            "latency_ms": latency_ms
        }]
    }

