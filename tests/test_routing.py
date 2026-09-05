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
