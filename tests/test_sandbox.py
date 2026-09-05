import pytest
from unittest.mock import patch, MagicMock
import pandas as pd
from agent.nodes.sandbox import sandbox_node

@patch("agent.nodes.sandbox.duckdb.connect")
def test_sandbox_node_success(mock_connect):
    mock_con = MagicMock()
    mock_connect.return_value = mock_con
    
    # Create a real pandas dataframe for accurate testing
    test_df = pd.DataFrame({
        "id": [1, 2, 3],
        "value": [10.5, 20.1, 30.0]
    })
    
    mock_con.execute.return_value.fetchdf.return_value = test_df
    
    state = {"sql_draft": "SELECT * FROM application_train LIMIT 3", "retry_count": 1}
    result = sandbox_node(state)
    
    assert result["error_context"] is None
    assert result["row_count"] == 3
    assert len(result["final_dataframe"]) == 3
    assert result["final_dataframe"][0]["id"] == 1
    assert result["statistical_context"]["row_count"] == 3
    assert "numeric_summary" in result["statistical_context"]

@patch("agent.nodes.sandbox.duckdb.connect")
def test_sandbox_node_error(mock_connect):
    mock_con = MagicMock()
    mock_connect.return_value = mock_con
    mock_con.execute.side_effect = Exception("Catalog Error: Table with name unknown does not exist!")
    
    state = {"sql_draft": "SELECT non_existent_col FROM application_train", "retry_count": 0}
    result = sandbox_node(state)
    
    assert "Catalog Error" in result["error_context"]
    assert result["retry_count"] == 1
