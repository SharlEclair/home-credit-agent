import json
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, AsyncMock, MagicMock
from api.main import app

client = TestClient(app)

@patch("api.main.AsyncSqliteSaver.from_conn_string")
@patch("api.main.create_graph")
def test_query_agent_success(mock_create_graph, mock_saver):
    mock_memory = AsyncMock()
    mock_saver.return_value.__aenter__.return_value = mock_memory

    mock_graph = MagicMock()
    mock_create_graph.return_value = mock_graph

    # Mock stream generator yielding a chunk
    async def mock_generator(*args, **kwargs):
        yield {"node_1": {"state_key": "val"}}
    
    mock_graph.astream.side_effect = mock_generator
    
    # Mock state.next empty (no interrupt)
    mock_state = MagicMock()
    mock_state.next = []
    mock_state.values = {
        "summary": "Success summary",
        "sql_draft": "SELECT *",
        "final_dataframe": [{"col1": 1}]
    }
    mock_graph.aget_state = AsyncMock(return_value=mock_state)
    
    response = client.post(
        "/query",
        json={"thread_id": "test-uuid", "user_query": "hello"}
    )
    
    assert response.status_code == 200
    
    events = [line for line in response.text.split("\r\n\r\n") if line.strip()]
    
    assert len(events) == 2
    
    assert "event: update" in events[0]
    assert '{"node_1": {"state_key": "val"}}' in events[0]
    
    assert "event: final_result" in events[1]
    assert "Success summary" in events[1]
    assert "SELECT *" in events[1]

@patch("api.main.AsyncSqliteSaver.from_conn_string")
@patch("api.main.create_graph")
def test_query_agent_interrupt(mock_create_graph, mock_saver):
    mock_memory = AsyncMock()
    mock_saver.return_value.__aenter__.return_value = mock_memory

    mock_graph = MagicMock()
    mock_create_graph.return_value = mock_graph

    # Mock empty generator (graph pauses immediately)
    async def mock_generator(*args, **kwargs):
        return
        yield
        
    mock_graph.astream.side_effect = mock_generator
    
    # Mock state.next has interrupt
    mock_state = MagicMock()
    mock_state.next = ["node_1"]
    mock_task = MagicMock()
    mock_interrupt = MagicMock()
    mock_interrupt.value = {"question": "What do you mean by bad loan?"}
    mock_task.interrupts = [mock_interrupt]
    mock_state.tasks = [mock_task]
    
    mock_graph.aget_state = AsyncMock(return_value=mock_state)
    
    response = client.post(
        "/query",
        json={"thread_id": "test-uuid", "user_query": "how many bad loans?"}
    )
    
    assert response.status_code == 200
    events = [line for line in response.text.split("\r\n\r\n") if line.strip()]
    
    assert len(events) == 1
    assert "event: interrupt" in events[0]
    assert "What do you mean by bad loan?" in events[0]
