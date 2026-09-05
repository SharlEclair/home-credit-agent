import json
from typing import Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage
from agent.state import AgentState, SynthesizerOutput
from agent.llm_factory import get_synthesizer_llm

SYNTHESIZER_PROMPT = """You are a senior Data Scientist specializing in Home Credit Default Risk.
Your task is to synthesize the results of an executed SQL query into a comprehensive natural language summary and optionally provide a JSON configuration for a Plotly chart.

The user asked: {query}
The SQL executed was: {sql}
The statistical context of the full result set is:
{stats}

The first 100 rows of the result set (as a list of dictionaries) is:
{data}

Guidelines:
1. Provide a comprehensive `summary` answering the user's question. You must reference the `statistical_context` to ensure mathematical correctness, as the raw data subset might only contain 100 rows.
2. If the data is suitable for visualization (e.g., aggregations, time-series, categorical comparisons), provide a `plotly_json` configuration (valid JSON string representing a Plotly Figure) that can be passed directly to a Plotly frontend. If not, leave it empty.
"""

def synthesizer_node(state: AgentState) -> Dict[str, Any]:
    """Synthesizes the execution results into a natural language summary and Plotly JSON."""
    llm = get_synthesizer_llm().with_structured_output(SynthesizerOutput)
    
    stats_str = json.dumps(state.get("statistical_context", {}), indent=2)
    # We pass the final_dataframe since it's already truncated and safe for LLM context window
    data_str = json.dumps(state.get("final_dataframe", []), indent=2)
    
    prompt = SYNTHESIZER_PROMPT.format(
        query=state["user_query"],
        sql=state.get("sql_draft", ""),
        stats=stats_str,
        data=data_str
    )
    
    try:
        result: SynthesizerOutput = llm.invoke([HumanMessage(content=prompt)])
        clean_plotly_json = result.plotly_json.strip() if result.plotly_json else None
        if clean_plotly_json in ("", "{}", "null", "None", "none"):
            clean_plotly_json = None
            
        return {
            "summary": result.summary,
            "plotly_json": clean_plotly_json,
            "messages": [("assistant", result.summary)]
        }
    except Exception as e:
        row_count = len(state.get("final_dataframe", []))
        summary_text = f"Query executed successfully with {row_count} rows returned. Statistical context: {stats_str}"
        return {
            "summary": summary_text,
            "plotly_json": None,
            "messages": [("assistant", summary_text)]
        }
