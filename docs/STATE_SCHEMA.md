# LangGraph AgentState Definition

The state must be a `typing.TypedDict` and utilize `operator.add` reducers for lists so that errors and messages append rather than overwrite.

## Schema Requirements:
```python
from typing import TypedDict, Annotated, List, Any
import operator
from langchain_core.messages import AnyMessage

class AgentState(TypedDict):
    messages: Annotated[List[AnyMessage], operator.add] # Chat memory
    user_query: str
    thread_id: str
    retrieved_ddl: str
    sql_draft: str
    execution_errors: Annotated[List[str], operator.add]
    retry_count: int
    final_dataframe: Any # pandas DataFrame
    statistical_context: str # Stores p-values or test results from Python heuristic
    summary_text: str
    plotly_json: dict