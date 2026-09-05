import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from fastapi.testclient import TestClient

from agent.nodes.sql_generator import sql_generator_node
from agent.nodes.fallback_sql_generator import fallback_sql_generator_node
from agent.state import SqlGeneratorOutput
from agent.llm_factory import _get_api_key, get_sql_engine_llm
from ui.diff_viewer import generate_unified_diff
from api.main import app

client = TestClient(app)

@patch("agent.nodes.sql_generator.get_sql_engine_llm")
def test_sql_generator_node_records_history_and_model_tier(mock_get_llm):
    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_get_llm.return_value = mock_llm
    mock_llm.with_structured_output.return_value = mock_structured
    
    mock_structured.invoke.return_value = SqlGeneratorOutput(
        sql_draft="SELECT SK_ID_CURR, AMT_CREDIT FROM application_train LIMIT 10"
    )
    
    state = {
        "user_query": "Show credit amounts",
        "table_schemas": "table application_train (SK_ID_CURR INT, AMT_CREDIT FLOAT)",
        "retry_count": 0
    }
    config = {"configurable": {"model_tier": "gemini-3.1-pro"}}
    
    result = sql_generator_node(state, config)
    
    mock_get_llm.assert_called_once_with(model_name="gemini-3.1-pro")
    assert result["sql_draft"] == "SELECT SK_ID_CURR, AMT_CREDIT FROM application_train LIMIT 10"
    assert result["sql_draft_history"] == ["SELECT SK_ID_CURR, AMT_CREDIT FROM application_train LIMIT 10"]

@patch("agent.nodes.fallback_sql_generator.get_synthesizer_llm")
def test_fallback_sql_generator_node_records_history(mock_get_llm):
    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_get_llm.return_value = mock_llm
    mock_llm.with_structured_output.return_value = mock_structured
    
    mock_structured.invoke.return_value = SqlGeneratorOutput(
        sql_draft="SELECT SK_ID_CURR, SUM(AMT_CREDIT) FROM application_train GROUP BY SK_ID_CURR"
    )
    
    state = {
        "user_query": "Show total credit",
        "table_schemas": "table application_train (SK_ID_CURR INT, AMT_CREDIT FLOAT)",
        "error_context": "BinderError: Table not found",
        "sql_draft": "SELECT * FROM bad_table"
    }
    
    result = fallback_sql_generator_node(state)
    assert result["sql_draft"] == "SELECT SK_ID_CURR, SUM(AMT_CREDIT) FROM application_train GROUP BY SK_ID_CURR"
    assert result["sql_draft_history"] == ["SELECT SK_ID_CURR, SUM(AMT_CREDIT) FROM application_train GROUP BY SK_ID_CURR"]

def test_unified_diff_generation():
    old_sql = "SELECT client_id, credit FROM applications"
    new_sql = "SELECT SK_ID_CURR, AMT_CREDIT FROM application_train"
    
    diff = generate_unified_diff(old_sql, new_sql, "Draft 1 (Failed)", "Draft 2 (Healed)")
    assert "--- Draft 1 (Failed)" in diff
    assert "+++ Draft 2 (Healed)" in diff
    assert "-SELECT client_id, credit FROM applications" in diff
    assert "+SELECT SK_ID_CURR, AMT_CREDIT FROM application_train" in diff

@patch("api.main.AsyncSqliteSaver.from_conn_string")
@patch("api.main.create_graph")
def test_query_agent_passes_settings_and_returns_draft_history(mock_create_graph, mock_saver):
    mock_memory = AsyncMock()
    mock_saver.return_value.__aenter__.return_value = mock_memory
    mock_graph = MagicMock()
    mock_create_graph.return_value = mock_graph

    async def mock_generator(*args, **kwargs):
        # Verify kwargs or config
        yield {"sql_generator": {"sql_draft": "SELECT 1"}}

    mock_graph.astream.side_effect = mock_generator

    mock_state = MagicMock()
    mock_state.next = []
    mock_state.values = {
        "summary": "Report summary",
        "sql_draft": "SELECT SK_ID_CURR FROM application_train",
        "sql_draft_history": ["SELECT id FROM app", "SELECT SK_ID_CURR FROM application_train"],
        "final_dataframe": [{"SK_ID_CURR": 100001}]
    }
    mock_graph.aget_state = AsyncMock(return_value=mock_state)

    response = client.post(
        "/query",
        json={
            "thread_id": "test-uuid-phase1",
            "user_query": "show clients",
            "max_retries": 2,
            "model_tier": "gemini-3.1-pro"
        }
    )

    assert response.status_code == 200
    events = [line for line in response.text.split("\r\n\r\n") if line.strip()]
    assert len(events) == 2
    final_event = events[1]
    assert "sql_draft_history" in final_event
    assert "SELECT id FROM app" in final_event
    assert "SELECT SK_ID_CURR FROM application_train" in final_event

def test_api_key_validation_missing():
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="Gemini API key is not configured"):
            _get_api_key()
