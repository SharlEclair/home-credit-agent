import pytest
from unittest.mock import MagicMock, patch
from ui.erd_viewer import HOME_CREDIT_MERMAID_ERD, render_warehouse_erd_expander
from ui.chart_builder import render_dynamic_chart
from api.schemas import FinalResultEvent
from agent.nodes.synthesizer import synthesizer_node
from agent.state import SynthesizerOutput

def test_erd_mermaid_syntax():
    """Verify that HOME_CREDIT_MERMAID_ERD contains core tables and join relationships."""
    assert "erDiagram" in HOME_CREDIT_MERMAID_ERD
    assert "application_train" in HOME_CREDIT_MERMAID_ERD
    assert "bureau" in HOME_CREDIT_MERMAID_ERD
    assert "previous_application" in HOME_CREDIT_MERMAID_ERD
    assert "SK_ID_CURR" in HOME_CREDIT_MERMAID_ERD

def test_final_result_event_phase2_schema():
    """Verify FinalResultEvent serializes Phase 2 chart and telemetry fields."""
    event = FinalResultEvent(
        summary="Analysis completed.",
        recommended_chart_type="bar",
        chart_x="TARGET",
        chart_y="avg_credit",
        trace_metrics=[
            {"node": "router", "model": "gemini-3.8-flash", "latency_ms": 120},
            {"node": "synthesizer", "model": "gemini-3.1-pro", "latency_ms": 450},
        ],
        final_dataframe=[{"TARGET": 0, "avg_credit": 500000}]
    )
    json_str = event.model_dump_json()
    assert "recommended_chart_type" in json_str
    assert "bar" in json_str
    assert "trace_metrics" in json_str
    assert "gemini-3.1-pro" in json_str

def test_chart_builder_empty_data():
    """Verify render_dynamic_chart returns False for empty or invalid data."""
    assert render_dynamic_chart([]) is False
    assert render_dynamic_chart(None) is False
    assert render_dynamic_chart([{"only_one_col": 1}]) is False

@patch("streamlit.plotly_chart")
@patch("streamlit.segmented_control")
@patch("streamlit.columns")
def test_chart_builder_rendering(mock_columns, mock_segmented_control, mock_plotly):
    """Verify render_dynamic_chart successfully creates figures for multi-column tabular data."""
    mock_col1 = MagicMock()
    mock_col2 = MagicMock()
    mock_columns.return_value = (mock_col1, mock_col2)
    mock_segmented_control.return_value = "Bar"
    
    sample_data = [
        {"TARGET": 0, "avg_credit": 500000},
        {"TARGET": 1, "avg_credit": 450000}
    ]
    
    result = render_dynamic_chart(
        sample_data,
        recommended_chart_type="bar",
        chart_x="TARGET",
        chart_y="avg_credit"
    )
    assert result is True
    assert mock_plotly.called

@patch("agent.nodes.synthesizer.get_synthesizer_llm")
def test_synthesizer_node_phase2_output(mock_get_llm):
    """Verify synthesizer_node returns recommended_chart_type and trace_metrics."""
    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = SynthesizerOutput(
        summary="Defaulting clients borrow less on average.",
        recommended_chart_type="bar",
        chart_x="TARGET",
        chart_y="avg_credit"
    )
    mock_llm_instance = MagicMock()
    mock_llm_instance.with_structured_output.return_value = mock_structured_llm
    mock_get_llm.return_value = mock_llm_instance

    state = {
        "user_query": "What is the average credit by target?",
        "sql_draft": "SELECT TARGET, AVG(AMT_CREDIT) as avg_credit FROM application_train GROUP BY TARGET",
        "statistical_context": {"row_count": 2},
        "final_dataframe": [{"TARGET": 0, "avg_credit": 500000}, {"TARGET": 1, "avg_credit": 450000}],
        "messages": []
    }

    result = synthesizer_node(state)
    assert result["recommended_chart_type"] == "bar"
    assert result["chart_x"] == "TARGET"
    assert result["chart_y"] == "avg_credit"
    assert "trace_metrics" in result
    assert result["trace_metrics"][0]["node"] == "synthesizer"
    assert result["trace_metrics"][0]["latency_ms"] >= 0
