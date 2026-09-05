from langgraph.graph import END
from langchain_core.runnables.config import RunnableConfig
from agent.state import AgentState

def route_after_router(state: AgentState) -> str:
    """Routes based on the user's intent."""
    if state.get("intent") == "analytical":
        return "schema_retriever"
    # If chit_chat or anything else that doesn't require data
    return END

def route_after_sandbox(state: AgentState, config: RunnableConfig) -> str:
    """Evaluates sandbox execution to self-heal or proceed to synthesis."""
    max_retries = config.get("configurable", {}).get("max_retries", 3)
    current_retry = state.get("retry_count", 0)
    
    if state.get("error_context"):
        if current_retry < max_retries:
            # Self-heal loop: feed error back to standard SQL Generator
            return "sql_generator"
        elif current_retry == max_retries and max_retries > 0:
            # Reached max standard retries, escalate to high-reasoning fallback node
            return "fallback_sql_generator"
        elif current_retry > max_retries:
            # Failed after fallback escalation
            return "synthesizer"
        else:
            # max_retries is 0 and we failed immediately
            return "synthesizer"
            
    # Execution succeeded, proceed to semantic validation
    return "validator"

def route_after_validator(state: AgentState, config: RunnableConfig) -> str:
    """Evaluates semantic validation to self-heal or proceed to synthesis."""
    max_retries = config.get("configurable", {}).get("max_retries", 3)
    current_retry = state.get("retry_count", 0)
    
    if state.get("error_context"):
        if current_retry < max_retries:
            return "sql_generator"
        elif current_retry == max_retries and max_retries > 0:
            return "fallback_sql_generator"
        else:
            return "synthesizer"
            
    # Validation succeeded
    return "synthesizer"
