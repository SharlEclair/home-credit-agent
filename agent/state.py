import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from pydantic import BaseModel, Field

class AgentState(TypedDict):
    """Core hybrid state representing the current checkpoint in LangGraph."""
    
    # Standard conversation and input
    messages: Annotated[list, operator.add]
    user_query: str
    
    # HITL Context
    clarification_response: Optional[str]
    
    # Node 1: Router
    intent: Optional[str]
    
    # Node 2: Schema Retriever
    table_schemas: Optional[str]
    
    # Node 3: SQL Generator
    sql_draft: Optional[str]
    sql_draft_history: Annotated[List[str], operator.add]

    
    # Node 4: Sandbox (Execution & Stats)
    row_count: Optional[int]
    statistical_context: Optional[Dict[str, Any]]
    final_dataframe: Optional[List[Dict[str, Any]]] # Max 100 rows for checkpoint serialization
    error_context: Optional[str]
    
    # Node 5: Synthesizer
    summary: Optional[str]
    plotly_json: Optional[str]
    recommended_chart_type: Optional[str]
    chart_x: Optional[str]
    chart_y: Optional[str]
    
    # Telemetry & Observability
    trace_metrics: Annotated[List[Dict[str, Any]], operator.add]
    
    # Guardrails
    retry_count: int


# Pydantic Output Schemas used by structured LLM calls

class RouterOutput(BaseModel):
    intent: str = Field(description="The classified intent of the user's query: 'analytical', 'ambiguous', or 'chit_chat'.")
    ambiguity_reason: Optional[str] = Field(None, description="If intent is 'ambiguous', explain exactly what needs clarification from the user (e.g. define 'bad loan').")
    chit_chat_response: Optional[str] = Field(None, description="If intent is 'chit_chat', provide a helpful, natural language conversational response to the user based on context or history.")

class SqlGeneratorOutput(BaseModel):
    sql_draft: str = Field(description="The generated DuckDB SQL query.")

class SynthesizerOutput(BaseModel):
    summary: str = Field(description="A comprehensive natural language summary of the insights.")
    recommended_chart_type: Optional[str] = Field(
        default="none",
        description="Recommended chart type: 'bar', 'line', 'scatter', 'pie', or 'none' if visualization is not suitable."
    )
    chart_x: Optional[str] = Field(
        default=None,
        description="Recommended column name for X-axis / categories if chart is recommended."
    )
    chart_y: Optional[str] = Field(
        default=None,
        description="Recommended column name for Y-axis / numeric values if chart is recommended."
    )
    plotly_json: Optional[str] = Field(
        default="",
        description="Legacy field - can remain empty string as Plotly is rendered client-side."
    )
