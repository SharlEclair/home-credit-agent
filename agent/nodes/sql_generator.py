import time
from typing import Dict, Any, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables.config import RunnableConfig
from agent.state import AgentState, SqlGeneratorOutput
from agent.llm_factory import get_sql_engine_llm
from agent.few_shot_retriever import retrieve_golden_exemplars, format_golden_exemplars_prompt

SQL_PROMPT = """You are an expert Data Engineer writing DuckDB SQL for the Home Credit Default Risk database.

Here are the retrieved table schemas that might be relevant to the user's query:
{schemas}
{few_shot_prompt}
Guidelines:
1. ONLY generate valid DuckDB SQL syntax.
2. The dataset has 3 main tables: `application_train`, `bureau`, and `previous_application`. They join on `SK_ID_CURR`.
3. When joining 1-to-many child tables (`bureau` or `previous_application`), ALWAYS pre-aggregate them inside a CTE on `SK_ID_CURR` before joining to prevent Cartesian row duplication.
4. Select only the columns and aggregations needed to answer the user request.
5. Select columns in the logical order requested by the user prompt.
6. Do not include markdown code block syntax in the final output (e.g., no ```sql). Just the raw SQL text.
"""

def sql_generator_node(state: AgentState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """Generates a DuckDB SQL query from the retrieved schemas and handles iterative corrections."""
    start_time = time.perf_counter()
    model_tier = (config or {}).get("configurable", {}).get("model_tier") or "gemini-3.8-flash"
    llm = get_sql_engine_llm(model_name=model_tier).with_structured_output(SqlGeneratorOutput)
    
    # Phase 3: Retrieve relevant golden DuckDB SQL exemplars via ChromaDB
    exemplars = retrieve_golden_exemplars(state.get("user_query", ""), n_results=2)
    few_shot_prompt = format_golden_exemplars_prompt(exemplars)
    
    error_context = ""
    if state.get("error_context") and state.get("retry_count", 0) > 0:
        error_context = f"\n\n[ACTIONABLE CRITIQUE & REVISION REQUIRED]\nYour previous SQL query failed validation:\n{state['error_context']}\n\nReview the critique carefully and generate a revised SQL query that directly fixes the identified issues."
        
    messages = [
        SystemMessage(content=SQL_PROMPT.format(schemas=state["table_schemas"], few_shot_prompt=few_shot_prompt)),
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
            "node": "sql_generator",
            "model": model_tier,
            "latency_ms": latency_ms
        }]
    }

