import time
from typing import Dict, Any, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables.config import RunnableConfig
import langgraph.types
from agent.state import AgentState, RouterOutput
from agent.llm_factory import get_router_llm

ROUTER_PROMPT = """You are the entry router for the Home Credit Default Risk data warehouse.
Your goal is to categorize the user's query and identify any ambiguous business terminology that requires clarification before writing SQL.

Categories:
- 'analytical': A query that can be answered by querying the database (e.g. "what is the average credit?", "how many bad loans?").
- 'chit_chat': A general greeting, question about previous conversation context (e.g. "what did i just ask now?", "what was my previous question?"), question about capabilities, or non-data request (e.g. "hello", "who are you").

Ambiguity Check:
If the query contains ambiguous business terms (e.g., "bad loan", "risky client", "good customer", "high income", "recent") that are NOT strictly defined, you MUST classify the intent as 'ambiguous' and ask for clarification in `ambiguity_reason`.
For example, if the user asks "how many bad loans are there?", you should ask: "How do you define a 'bad loan'? (e.g., TARGET = 1, or late payments?)".
Do not ask for clarification if the query uses explicit column definitions or standard aggregations.

Chit-Chat Handling:
If the intent is 'chit_chat', you MUST formulate a direct, polite, and helpful answer in `chit_chat_response`. Use the provided Conversation History to accurately answer meta-questions such as "what did i just ask now?".
"""

def router_node(state: AgentState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """Classifies the user query, generates chit-chat responses, and handles semantic ambiguity interrupts."""
    start_time = time.perf_counter()
    model_name = "gemini-3.8-flash"
    llm = get_router_llm().with_structured_output(RouterOutput)
    
    # Format recent conversation history if available
    history_lines = []
    for m in state.get("messages", []):
        if isinstance(m, tuple) and len(m) == 2:
            role, content = m
            history_lines.append(f"{role.capitalize()}: {content}")
        elif hasattr(m, "type") and hasattr(m, "content"):
            history_lines.append(f"{m.type.capitalize()}: {m.content}")
        elif isinstance(m, dict) and "role" in m and "content" in m:
            history_lines.append(f"{m['role'].capitalize()}: {m['content']}")

    history_str = "\n".join(history_lines[-10:]) if history_lines else "No previous conversation."
    user_prompt = f"Conversation History:\n{history_str}\n\nCurrent User Query: {state['user_query']}"
    
    messages = [
        SystemMessage(content=ROUTER_PROMPT),
        HumanMessage(content=user_prompt)
    ]
    
    result: RouterOutput = llm.invoke(messages)
    latency_ms = round((time.perf_counter() - start_time) * 1000)
    trace_entry = {
        "node": "router",
        "model": model_name,
        "latency_ms": latency_ms
    }
    
    if result.intent == "ambiguous":
        # Trigger Human-In-The-Loop interrupt for clarification
        # The user's response will be sent back via Command(resume="...")
        user_clarification = langgraph.types.interrupt(
            {"question": result.ambiguity_reason}
        )
        
        # After resuming, we append the clarification to the user_query and route as analytical
        clarified_query = f"{state['user_query']}\n\nUser Clarification: {user_clarification}"
        return {
            "intent": "analytical",
            "user_query": clarified_query,
            "clarification_response": user_clarification,
            "trace_metrics": [trace_entry]
        }
        
    if result.intent == "chit_chat":
        response_text = result.chit_chat_response or "Hello! I am your Home Credit Default Risk data analyst. How can I help you today?"
        return {
            "intent": "chit_chat",
            "summary": response_text,
            "messages": [("assistant", response_text)],
            "plotly_json": None,
            "sql_draft": None,
            "final_dataframe": None,
            "statistical_context": None,
            "error_context": None,
            "trace_metrics": [trace_entry]
        }

    return {
        "intent": result.intent,
        "trace_metrics": [trace_entry]
    }
