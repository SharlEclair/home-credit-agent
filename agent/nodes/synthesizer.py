import json
import time
from typing import Dict, Any, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables.config import RunnableConfig
from agent.state import AgentState, SynthesizerOutput
from agent.llm_factory import get_synthesizer_llm

SYNTHESIZER_PROMPT = """You are a senior Data Scientist specializing in Home Credit Default Risk.
Your task is to synthesize the results of an executed SQL query into a comprehensive natural language summary and recommend the most effective visualization for the frontend.

The user asked: {query}
The SQL executed was: {sql}
The statistical context of the full result set is:
{stats}

The first 100 rows of the result set (as a list of dictionaries) is:
{data}

Guidelines:
1. Provide a comprehensive `summary` answering the user's question. You must reference the `statistical_context` to ensure mathematical correctness, as the raw data subset might only contain 100 rows.
2. If the data is suitable for visualization (e.g., aggregations, distributions, categorical comparisons, time-series, or rankings):
   - Set `recommended_chart_type` to one of: 'bar', 'line', 'scatter', 'pie'.
   - Set `chart_x` to the recommended column name for categories or X-axis (e.g. 'TARGET', 'NAME_CONTRACT_TYPE', 'SK_ID_CURR').
   - Set `chart_y` to the recommended column name for metrics or Y-axis (e.g. 'avg_credit', 'AMT_ANNUITY', 'count').
   - If the data is a single scalar number or not suitable for plotting, set `recommended_chart_type` to 'none'.
"""

def synthesizer_node(state: AgentState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """Synthesizes the execution results into a natural language summary and chart recommendations."""
    start_time = time.perf_counter()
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
        latency_ms = round((time.perf_counter() - start_time) * 1000)
        
        chart_type = (result.recommended_chart_type or "none").strip().lower()
        if chart_type not in ("bar", "line", "scatter", "pie"):
            chart_type = "none"
            
        return {
            "summary": result.summary,
            "recommended_chart_type": chart_type,
            "chart_x": result.chart_x,
            "chart_y": result.chart_y,
            "plotly_json": None,
            "messages": [("assistant", result.summary)],
            "trace_metrics": [{
                "node": "synthesizer",
                "model": "gemini-3.1-pro",
                "latency_ms": latency_ms
            }]
        }
    except Exception as e:
        latency_ms = round((time.perf_counter() - start_time) * 1000)
        row_count = len(state.get("final_dataframe", []))
        summary_text = f"Query executed successfully with {row_count} rows returned. Statistical context: {stats_str}"
        return {
            "summary": summary_text,
            "recommended_chart_type": "none",
            "chart_x": None,
            "chart_y": None,
            "plotly_json": None,
            "messages": [("assistant", summary_text)],
            "trace_metrics": [{
                "node": "synthesizer",
                "model": "gemini-3.1-pro",
                "latency_ms": latency_ms
            }]
        }
