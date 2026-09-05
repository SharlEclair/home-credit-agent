from dotenv import load_dotenv

# Explicitly load environment variables from .env
load_dotenv()

import streamlit as st
import uuid
import json
import plotly.io as pio

from ui.api_client import stream_query, stream_resume

st.set_page_config(page_title="Home Credit Agent", layout="wide")
st.title("Home Credit Default Risk Agent")

# 1. Initialize State Machine
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "app_state" not in st.session_state:
    st.session_state.app_state = "IDLE"  # IDLE, STREAMING, AWAITING_INTERRUPT
if "messages" not in st.session_state:
    st.session_state.messages = []
if "interrupt_question" not in st.session_state:
    st.session_state.interrupt_question = None

# Sidebar for Thread Management & Diagnostics
with st.sidebar:
    st.header("Session Controls")
    st.caption(f"Thread ID: `{st.session_state.thread_id}`")
    if st.button("New Conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.app_state = "IDLE"
        st.session_state.interrupt_question = None
        st.rerun()
    
    with st.expander("System State"):
        st.write(f"App State: `{st.session_state.app_state}`")
        st.write(f"Total Messages: `{len(st.session_state.messages)}`")

# Render existing chat history
for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        # Render historical traces (Glassbox Interactive Timeline)
        if msg.get("trace"):
            with st.status("Agent Execution Trace", state="complete"):
                for t in msg["trace"]:
                    st.write(f"Node: `{t}`")
        
        # Render main text content
        if "content" in msg and msg["content"]:
            st.markdown(msg["content"])
            
        # Render Error Details if present
        if msg.get("error_details"):
            with st.expander("View Error Traceback"):
                st.code(msg["error_details"])
            
        # Render Plotly Chart safely with unique element keys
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
                
        # Render Raw Data
        if msg.get("final_dataframe"):
            with st.expander("View Raw Data"):
                st.dataframe(msg["final_dataframe"])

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
        final_dataframe = final_payload.get("final_dataframe")
        
        # Save to history for persistence across reruns
        st.session_state.messages.append({
            "role": "assistant",
            "content": summary,
            "plotly_json": plotly_json,
            "sql_draft": sql_draft,
            "final_dataframe": final_dataframe,
            "trace": trace_log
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
            stream = stream_resume(st.session_state.thread_id, last_msg["content"])
            st.session_state.is_resuming = False
            process_sse_stream(stream)
        else:
            stream = stream_query(st.session_state.thread_id, last_msg["content"])
            process_sse_stream(stream)
