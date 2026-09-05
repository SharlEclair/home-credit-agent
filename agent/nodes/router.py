from typing import Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage
import langgraph.types
from agent.state import AgentState, RouterOutput
from agent.llm_factory import get_router_llm

ROUTER_PROMPT = """You are the entry router for the Home Credit Default Risk data warehouse.
Your goal is to categorize the user's query and identify any ambiguous business terminology that requires clarification before writing SQL.

Categories:
- 'analytical': A query that can be answered by querying the database (e.g. "what is the average credit?", "how many bad loans?").
- 'chit_chat': A general greeting or non-data request (e.g. "hello", "who are you").

Ambiguity Check:
If the query contains ambiguous business terms (e.g., "bad loan", "risky client", "good customer", "high income", "recent") that are NOT strictly defined, you MUST classify the intent as 'ambiguous' and ask for clarification in `ambiguity_reason`.
For example, if the user asks "how many bad loans are there?", you should ask: "How do you define a 'bad loan'? (e.g., TARGET = 1, or late payments?)".
Do not ask for clarification if the query uses explicit column definitions or standard aggregations.
"""

def router_node(state: AgentState) -> Dict[str, Any]:
    """Classifies the user query and handles semantic ambiguity interrupts."""
    llm = get_router_llm().with_structured_output(RouterOutput)
    
    messages = [
        SystemMessage(content=ROUTER_PROMPT),
        HumanMessage(content=state["user_query"])
    ]
    
    result: RouterOutput = llm.invoke(messages)
    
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
            "clarification_response": user_clarification
        }
        
    return {"intent": result.intent}
