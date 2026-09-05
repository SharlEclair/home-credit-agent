import pytest
from langgraph.graph import END
from agent.edges.routing import route_after_router, route_after_sandbox, route_after_validator

def test_route_after_router_analytical():
    state = {"intent": "analytical"}
    assert route_after_router(state) == "schema_retriever"

def test_route_after_router_chit_chat():
    state = {"intent": "chit_chat"}
    assert route_after_router(state) == END

def test_route_after_sandbox_success():
    state = {"error_context": None}
    config = {"configurable": {"max_retries": 3}}
    assert route_after_sandbox(state, config) == "validator"

def test_route_after_sandbox_retry():
    state = {"error_context": "Some error", "retry_count": 1}
    config = {"configurable": {"max_retries": 3}}
    assert route_after_sandbox(state, config) == "sql_generator"

def test_route_after_sandbox_fallback_escalation():
    state = {"error_context": "Some error", "retry_count": 3}
    config = {"configurable": {"max_retries": 3}}
    assert route_after_sandbox(state, config) == "fallback_sql_generator"

def test_route_after_sandbox_zero_shot_failure():
    state = {"error_context": "Some error", "retry_count": 0}
    config = {"configurable": {"max_retries": 0}}
    assert route_after_sandbox(state, config) == "synthesizer"

def test_route_after_validator_success():
    state = {"error_context": None}
    config = {"configurable": {"max_retries": 3}}
    assert route_after_validator(state, config) == "synthesizer"

def test_route_after_validator_retry():
    state = {"error_context": "Semantic validation failed", "retry_count": 1}
    config = {"configurable": {"max_retries": 3}}
    assert route_after_validator(state, config) == "sql_generator"

from unittest.mock import patch, MagicMock
from agent.nodes.router import router_node
from agent.state import RouterOutput

@patch("agent.nodes.router.get_router_llm")
def test_router_node_chit_chat(mock_get_router_llm):
    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_get_router_llm.return_value = mock_llm
    mock_llm.with_structured_output.return_value = mock_structured
    
    mock_structured.invoke.return_value = RouterOutput(
        intent="chit_chat",
        chit_chat_response="You just asked about bad loans."
    )
    
    state = {
        "user_query": "what did i just ask now?",
        "messages": [
            ("user", "Show me bad loans"),
            ("assistant", "Here are the bad loans..."),
            ("user", "what did i just ask now?")
        ],
        "plotly_json": '{"data": [{"type": "bar"}]}',
        "sql_draft": "SELECT * FROM application_train",
        "final_dataframe": [{"a": 1}],
        "statistical_context": {"mean": 10}
    }
    
    result = router_node(state)
    assert result["intent"] == "chit_chat"
    assert result["summary"] == "You just asked about bad loans."
    assert result["plotly_json"] is None
    assert result["sql_draft"] is None
    assert result["final_dataframe"] is None
    assert result["statistical_context"] is None
    assert result["error_context"] is None
    assert ("assistant", "You just asked about bad loans.") in result["messages"]

@patch("agent.nodes.router.get_router_llm")
def test_router_node_analytical(mock_get_router_llm):
    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_get_router_llm.return_value = mock_llm
    mock_llm.with_structured_output.return_value = mock_structured
    
    mock_structured.invoke.return_value = RouterOutput(
        intent="analytical"
    )
    
    state = {
        "user_query": "What is the average credit amount?",
        "messages": [("user", "What is the average credit amount?")]
    }
    
    result = router_node(state)
    assert result["intent"] == "analytical"

