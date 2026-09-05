from typing import Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage
from agent.state import AgentState, SqlGeneratorOutput
from agent.llm_factory import get_sql_engine_llm

SQL_PROMPT = """You are an expert Data Engineer writing DuckDB SQL for the Home Credit Default Risk database.

Here are the retrieved table schemas that might be relevant to the user's query:
{schemas}

Guidelines:
1. ONLY generate valid DuckDB SQL syntax.
2. The dataset has 3 main tables: `application_train`, `bureau`, and `previous_application`. They join on `SK_ID_CURR`.
3. Select only the columns and aggregations needed to answer the user request.
4. Select columns in the logical order requested by the user prompt.
5. Do not include markdown code block syntax in the final output (e.g., no ```sql). Just the raw SQL text.
"""

def sql_generator_node(state: AgentState) -> Dict[str, Any]:
    """Generates a DuckDB SQL query from the retrieved schemas and handles iterative corrections."""
    llm = get_sql_engine_llm().with_structured_output(SqlGeneratorOutput)
    
    error_context = ""
    if state.get("error_context") and state.get("retry_count", 0) > 0:
        error_context = f"\n\n[ACTIONABLE CRITIQUE & REVISION REQUIRED]\nYour previous SQL query failed validation:\n{state['error_context']}\n\nReview the critique carefully and generate a revised SQL query that directly fixes the identified issues."
        
    messages = [
        SystemMessage(content=SQL_PROMPT.format(schemas=state["table_schemas"])),
        HumanMessage(content=state["user_query"] + error_context)
    ]
    
    result: SqlGeneratorOutput = llm.invoke(messages)
    
    sql = result.sql_draft.strip()
    if sql.startswith("```sql"):
        sql = sql[6:]
    if sql.endswith("```"):
        sql = sql[:-3]
        
    return {"sql_draft": sql.strip()}
