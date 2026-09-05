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
    if st.button("New Conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.app_state = "IDLE"
        st.session_state.interrupt_question = None
        st.rerun()
    
    with st.expander("System State"):
        st.write(f"App State: `{st.session_state.app_state}`")
        st.write(f"Total Messages: `{len(st.session_state.messages)}`")

# Render existing chat history
for msg in st.session_state.messages:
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
            
        # Render Plotly Chart safely
        if msg.get("plotly_json"):
            try:
                fig = pio.from_json(msg["plotly_json"])
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                st.error("Visualization failed to render. Falling back to summary.")
                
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

# 2. Chat Input and Event Loop
disable_input = (st.session_state.app_state == "STREAMING")

if st.session_state.app_state == "AWAITING_INTERRUPT":
    st.warning(f"**Agent Question:** {st.session_state.interrupt_question}")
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
        # If the last message was the initial query, hit /query
        # If it was a clarification response, we hit /resume
        # We can differentiate by checking if the previous AI message was an interrupt.
        # But actually, checking if we just came from an interrupt is easier.
        # The easiest way: look at the trace history or simply check if this is the first turn
        # or if the previous agent response ended without a final_result.
        
        # A simpler robust way: stream_resume if the graph was paused. 
        # But how do we know if it was paused? The fact we are in STREAMING but the last user message was a response.
        # A simple heuristic: if messages length > 1 and the (len-2) message doesn't have a final payload, we are resuming.
        # Alternatively, we can explicitly track `is_resuming` in session_state.
        
        is_resuming = st.session_state.get("is_resuming", False)
        
        if is_resuming:
            stream = stream_resume(st.session_state.thread_id, last_msg["content"])
            st.session_state.is_resuming = False
            process_sse_stream(stream)
        else:
            stream = stream_query(st.session_state.thread_id, last_msg["content"])
            process_sse_stream(stream)
