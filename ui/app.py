import sys
from pathlib import Path

# Ensure project root is in sys.path for Streamlit imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

# Explicitly load environment variables from .env
load_dotenv()

import streamlit as st
import uuid
import json
import plotly.io as pio

from ui.api_client import stream_query, stream_resume
from ui.diff_viewer import render_sql_self_healing_diff
from ui.erd_viewer import render_warehouse_erd_expander
from ui.chart_builder import render_dynamic_chart
from ui.export_report import render_report_export_buttons
from ui.health_drawer import render_system_health_drawer

st.set_page_config(page_title="Home Credit Agent", layout="wide")
st.title("Home Credit Default Risk Agent")
st.caption("Production-grade LangGraph Multi-Agent Architecture for Enterprise Analytics")

# Lakehouse KPI Summary Metric Cards
kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
with kpi_col1:
    with st.container(border=True):
        st.metric(
            label="Total Lakehouse Records",
            value="205,955",
            delta="3 Parquet Tables",
            help="Active analytical warehouse records across application_train (20k), bureau (94k), and previous_application (91k)"
        )
with kpi_col2:
    with st.container(border=True):
        st.metric(
            label="Relational Schema",
            value="SK_ID_CURR",
            delta="Primary Join Key",
            help="Star/snowflake schema joined on SK_ID_CURR with pre-aggregation CTE guardrails"
        )
with kpi_col3:
    with st.container(border=True):
        st.metric(
            label="Semantic Features",
            value="177 Columns",
            delta="ChromaDB RAG",
            help="Vectorized schema catalogue and rich column definitions indexed in ChromaDB"
        )
with kpi_col4:
    with st.container(border=True):
        st.metric(
            label="Benchmark Accuracy",
            value="100%",
            delta="Self-Healing Loop",
            help="Validated across 10 analytical benchmarks with deterministic semantic checking"
        )

# 1. Initialize State Machine
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "app_state" not in st.session_state:
    st.session_state.app_state = "IDLE"  # IDLE, STREAMING, AWAITING_INTERRUPT
if "messages" not in st.session_state:
    st.session_state.messages = []
if "interrupt_question" not in st.session_state:
    st.session_state.interrupt_question = None
if "max_retries" not in st.session_state:
    st.session_state.max_retries = 3
if "model_tier" not in st.session_state:
    st.session_state.model_tier = "gemini-3.8-flash"

# Sidebar for Thread Management & Diagnostics
with st.sidebar:
    st.header("Session Controls")
    st.caption(f"Thread ID: `{st.session_state.thread_id}`")
    if st.button("New Conversation", type="primary", width="stretch"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.app_state = "IDLE"
        st.session_state.interrupt_question = None
        st.rerun()
        
    st.divider()
    st.header("Runtime Settings")
    st.caption("Apply to the next query in this thread.")
    
    MODEL_OPTIONS = {
        "Gemini 3.8 Flash (Balanced)": "gemini-3.8-flash",
        "Gemini 3.1 Pro (High Reasoning)": "gemini-3.1-pro",
        "Gemini 3.5 Flash Lite (Fastest)": "gemini-3.5-flash-lite",
    }
    
    current_tier_label = next(
        (lbl for lbl, val in MODEL_OPTIONS.items() if val == st.session_state.model_tier),
        list(MODEL_OPTIONS.keys())[0]
    )
    
    selected_model_label = st.selectbox(
        "Model Tier",
        options=list(MODEL_OPTIONS.keys()),
        index=list(MODEL_OPTIONS.keys()).index(current_tier_label),
        help="Select the Gemini model tier used for SQL generation and query reasoning."
    )
    st.session_state.model_tier = MODEL_OPTIONS[selected_model_label]
    
    st.session_state.max_retries = st.slider(
        "Max Self-Healing Retries",
        min_value=0,
        max_value=3,
        value=st.session_state.max_retries,
        help="Maximum self-healing loop retries before stopping or escalating."
    )
    
    st.divider()
    render_warehouse_erd_expander()

    st.divider()
    render_system_health_drawer()

    st.divider()
    with st.expander("Session State & Metrics"):
        st.write(f"App State: `{st.session_state.app_state}`")
        st.write(f"Total Messages: `{len(st.session_state.messages)}`")
        st.write(f"Active Model: `{st.session_state.model_tier}`")
        st.write(f"Max Retries: `{st.session_state.max_retries}`")


# Render existing chat history
for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        # Render historical traces (Glassbox Interactive Timeline with Per-Node Telemetry Badges)
        if msg.get("trace_metrics") or msg.get("trace"):
            with st.status("Agent Execution Trace", state="complete"):
                if msg.get("trace_metrics"):
                    for m in msg["trace_metrics"]:
                        node_lbl = m.get("node", "node")
                        model_lbl = m.get("model", "n/a")
                        lat_lbl = f"{m.get('latency_ms', 0)}ms"
                        st.markdown(
                            f":green-badge[{node_lbl}] :blue-badge[{model_lbl}] :gray-badge[{lat_lbl}]"
                        )
                elif msg.get("trace"):
                    for t in msg["trace"]:
                        st.write(f"Node: `{t}`")
        
        # Render main text content
        if "content" in msg and msg["content"]:
            st.markdown(msg["content"])
            
        # Render Error Details if present
        if msg.get("error_details"):
            with st.expander("View Error Traceback"):
                st.code(msg["error_details"])
            
        # Render Dynamic Client-Side Chart Switcher (Bar, Line, Scatter, Pie)
        chart_rendered = False
        if msg.get("final_dataframe"):
            chart_rendered = render_dynamic_chart(
                msg["final_dataframe"],
                recommended_chart_type=msg.get("recommended_chart_type"),
                chart_x=msg.get("chart_x"),
                chart_y=msg.get("chart_y"),
                key_prefix=f"msg_{idx}"
            )
            
        # Render Plotly Chart fallback safely with unique element keys if dynamic chart wasn't rendered
        if not chart_rendered:
            plotly_raw = msg.get("plotly_json")
            if plotly_raw:
                if isinstance(plotly_raw, dict):
                    try:
                        import plotly.graph_objects as go
                        fig = go.Figure(plotly_raw)
                        if fig and getattr(fig, "data", None):
                            st.plotly_chart(fig, key=f"plotly_chart_{idx}")
                    except Exception as e:
                        with st.expander("Visualization Notice"):
                            st.caption(f"Could not render chart: {e}")
                elif isinstance(plotly_raw, str) and plotly_raw.strip() not in ("", "{}", "null", "None", "none"):
                    try:
                        fig = pio.from_json(plotly_raw)
                        if fig and getattr(fig, "data", None):
                            st.plotly_chart(fig, key=f"plotly_chart_{idx}")
                    except Exception as e:
                        with st.expander("Visualization Notice"):
                            st.caption(f"Could not render chart: {e}")
                
        # Render Raw SQL
        if msg.get("sql_draft"):
            with st.expander("View Generated SQL"):
                st.code(msg["sql_draft"], language="sql")
                
        # Render SQL Self-Healing Diff if multiple drafts exist
        if msg.get("sql_draft_history") and len(msg["sql_draft_history"]) > 1:
            render_sql_self_healing_diff(msg["sql_draft_history"], key_prefix=f"msg_{idx}")
                
        # Render Raw Data
        if msg.get("final_dataframe"):
            with st.expander("View Raw Data"):
                st.dataframe(msg["final_dataframe"])
                
        # Phase 3: One-Click Executive Report Export (HTML & Markdown Briefs)
        if msg.get("content") or msg.get("sql_draft"):
            user_query_text = ""
            for prev_msg in reversed(st.session_state.messages[:idx]):
                if prev_msg.get("role") == "user":
                    user_query_text = prev_msg.get("content", "")
                    break
            render_report_export_buttons(msg, user_query=user_query_text, key_prefix=f"msg_{idx}")

def process_sse_stream(stream_generator):
    """Processes the SSE generator and renders live traces."""
    trace_log = []
    final_payload = None
    
    with st.status("Agent Executing...", expanded=True) as status:
        for event in stream_generator:
            if event.event == "update":
                data = json.loads(event.data)
                for node_name in data.keys():
                    msg = f"Node Transition: `{node_name}`"
                    st.write(msg)
                    trace_log.append(node_name)
                    
            elif event.event == "interrupt":
                data = json.loads(event.data)
                st.session_state.app_state = "AWAITING_INTERRUPT"
                st.session_state.interrupt_question = data.get("question", "Clarification needed.")
                status.update(label="Awaiting User Input", state="complete")
                st.rerun()
                
            elif event.event == "error":
                data = json.loads(event.data)
                err_msg = data.get("error", "Unknown error")
                err_details = data.get("details", "")
                st.error(f"Execution Error: {err_msg}")
                if err_details:
                    with st.expander("Error Details"):
                        st.code(err_details)
                status.update(label="Execution Failed", state="error")
                st.session_state.app_state = "IDLE"
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"⚠️ **Backend Execution Error**: {err_msg}",
                    "error_details": err_details,
                    "trace": trace_log
                })
                return
                
            elif event.event == "final_result":
                final_payload = json.loads(event.data)
                status.update(label="Execution Complete", state="complete")
                
    if final_payload:
        st.session_state.app_state = "IDLE"
        
        summary = final_payload.get("summary", "")
        plotly_json = final_payload.get("plotly_json")
        if isinstance(plotly_json, str) and plotly_json.strip() in ("", "{}", "null", "None", "none"):
            plotly_json = None
            
        sql_draft = final_payload.get("sql_draft")
        sql_draft_history = final_payload.get("sql_draft_history") or []
        final_dataframe = final_payload.get("final_dataframe")
        
        # Save to history for persistence across reruns
        st.session_state.messages.append({
            "role": "assistant",
            "content": summary,
            "recommended_chart_type": final_payload.get("recommended_chart_type"),
            "chart_x": final_payload.get("chart_x"),
            "chart_y": final_payload.get("chart_y"),
            "plotly_json": plotly_json,
            "sql_draft": sql_draft,
            "sql_draft_history": sql_draft_history,
            "final_dataframe": final_dataframe,
            "trace": trace_log,
            "trace_metrics": final_payload.get("trace_metrics") or []
        })
        st.rerun()
    else:
        st.session_state.app_state = "IDLE"
        st.session_state.messages.append({
            "role": "assistant",
            "content": "⚠️ Stream ended without final results. Please check server logs.",
            "trace": trace_log
        })
        st.rerun()

# 2. Suggestion Chips (shown before first message)
if not st.session_state.messages and st.session_state.app_state == "IDLE":
    sample_queries = {
        "📊 Credit by Target": "What is the average and maximum credit amount (AMT_CREDIT) grouped by loan target (TARGET)?",
        "🔝 Top 5 Annuities": "What are the top 5 largest loan annuity amounts (AMT_ANNUITY) along with their credit amount for clients who defaulted (TARGET = 1)?",
        "🤝 Prev Applications": "For clients with previous applications, what is the average number of previous applications per client for defaulting clients (TARGET = 1) versus non-defaulting clients (TARGET = 0)?",
        "⚠️ Bad Loans (HITL)": "Show me all the bad loans in the database",
    }
    st.markdown("##### 💡 Suggested Questions")
    selected_pill = st.pills(
        "Try asking:",
        list(sample_queries.keys()),
        label_visibility="collapsed"
    )
    if selected_pill:
        prompt = sample_queries[selected_pill]
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.app_state = "STREAMING"
        st.rerun()

# 3. Chat Input and Event Loop
disable_input = (st.session_state.app_state == "STREAMING")

if st.session_state.app_state == "AWAITING_INTERRUPT":
    st.info(f"🤔 **Clarification Required**: {st.session_state.interrupt_question}", icon="ℹ️")
    
    # Quick options for common ambiguous questions like "bad loans"
    q_lower = (st.session_state.interrupt_question or "").lower()
    if "bad loan" in q_lower or "target" in q_lower:
        st.write("Or select a standard definition:")
        cols = st.columns(3)
        if cols[0].button("Defaulted loans (TARGET = 1)"):
            st.session_state.messages.append({"role": "user", "content": "Clients with payment difficulties (TARGET = 1)"})
            st.session_state.app_state = "STREAMING"
            st.session_state.is_resuming = True
            st.session_state.interrupt_question = None
            st.rerun()
        if cols[1].button("Overdue loans (bureau)"):
            st.session_state.messages.append({"role": "user", "content": "Clients with overdue bureau credit (AMT_CREDIT_SUM_OVERDUE > 0)"})
            st.session_state.app_state = "STREAMING"
            st.session_state.is_resuming = True
            st.session_state.interrupt_question = None
            st.rerun()
        if cols[2].button("Both cohorts"):
            st.session_state.messages.append({"role": "user", "content": "Both defaulted clients and clients with overdue credit"})
            st.session_state.app_state = "STREAMING"
            st.session_state.is_resuming = True
            st.session_state.interrupt_question = None
            st.rerun()

    user_response = st.chat_input("Provide clarification...", disabled=disable_input)
    if user_response:
        st.session_state.messages.append({"role": "user", "content": user_response})
        st.session_state.app_state = "STREAMING"
        st.session_state.is_resuming = True
        st.session_state.interrupt_question = None
        st.rerun()

elif st.session_state.app_state == "IDLE":
    user_query = st.chat_input("Ask about Home Credit defaults...", disabled=disable_input)
    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        st.session_state.app_state = "STREAMING"
        st.rerun()

# Execute the stream after a rerun sets STREAMING state
if st.session_state.app_state == "STREAMING":
    last_msg = st.session_state.messages[-1]
    with st.chat_message("assistant"):
        is_resuming = st.session_state.get("is_resuming", False)
        
        if is_resuming:
            stream = stream_resume(
                st.session_state.thread_id,
                last_msg["content"],
                max_retries=st.session_state.get("max_retries", 3),
                model_tier=st.session_state.get("model_tier", "gemini-3.8-flash")
            )
            st.session_state.is_resuming = False
            process_sse_stream(stream)
        else:
            stream = stream_query(
                st.session_state.thread_id,
                last_msg["content"],
                max_retries=st.session_state.get("max_retries", 3),
                model_tier=st.session_state.get("model_tier", "gemini-3.8-flash")
            )
            process_sse_stream(stream)
