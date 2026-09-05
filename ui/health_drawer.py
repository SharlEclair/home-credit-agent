"""System Health & Diagnostics Drawer for Streamlit Sidebar.

Provides real-time visibility into DuckDB Lakehouse, ChromaDB Vector Store,
Gemini API authentication, and LangGraph SQLite checkpoint persistence.
"""

from typing import Optional, Dict, Any
import streamlit as st
from ui.api_client import get_system_health, BACKEND_URL


def render_system_health_drawer() -> None:
    """Renders an interactive diagnostics drawer in the Streamlit sidebar."""
    # Cache health state in session to prevent unnecessary HTTP round-trips
    if "system_health" not in st.session_state or st.session_state.get("system_health") is None:
        st.session_state["system_health"] = get_system_health()

    health: Dict[str, Any] = st.session_state["system_health"]
    status = health.get("status", "unreachable")
    components = health.get("components", {})

    # Determine status icon and label for the expander header
    if status == "healthy":
        header_title = "🟢 System Health: Operational"
        expanded_default = False
    elif status == "degraded":
        header_title = "🟡 System Health: Degraded"
        expanded_default = True
    else:
        header_title = "🔴 System Health: Offline"
        expanded_default = True

    with st.expander(header_title, expanded=expanded_default):
        # Top-level operational banner
        if status == "healthy":
            st.success("All platform components are operational.", icon="✅")
        elif status == "degraded":
            st.warning("Platform is running in degraded mode.", icon="⚠️")
        else:
            st.error(f"Cannot reach FastAPI backend at `{BACKEND_URL}`.", icon="🚨")

        # 1. DuckDB Lakehouse
        duck_comp = components.get("duckdb", {})
        duck_status = duck_comp.get("status", "error")
        if duck_status == "connected":
            tables = duck_comp.get("tables", [])
            st.markdown(
                f"**🦆 DuckDB Lakehouse:** :green[Connected]  \n"
                f"*Tables ({len(tables)}):* `{', '.join(tables)}`"
            )
        else:
            err = duck_comp.get("error", "Not reachable")
            st.markdown(f"**🦆 DuckDB Lakehouse:** :red[Error]  \n`{err}`")

        st.divider()

        # 2. ChromaDB Vector Store
        chroma_comp = components.get("chromadb", {})
        chroma_status = chroma_comp.get("status", "error")
        if chroma_status == "connected":
            cols = chroma_comp.get("collections", [])
            st.markdown(
                f"**🔮 ChromaDB RAG Store:** :green[Connected]  \n"
                f"*Collections ({len(cols)}):* `{', '.join(cols)}`"
            )
        else:
            err = chroma_comp.get("error", "Not reachable")
            st.markdown(f"**🔮 ChromaDB RAG Store:** :red[Error]  \n`{err}`")

        st.divider()

        # 3. Gemini AI API
        gemini_comp = components.get("gemini_api", {})
        gemini_status = gemini_comp.get("status", "missing")
        if gemini_status == "configured":
            prefix = gemini_comp.get("active_key_prefix", "Configured")
            st.markdown(
                f"**🤖 Gemini AI Engine:** :green[Authenticated]  \n"
                f"*Key Prefix:* `{prefix}`"
            )
        else:
            st.markdown(
                "**🤖 Gemini AI Engine:** :red[Missing Key]  \n"
                "Please configure `GEMINI_API_KEY` in `.env`."
            )

        st.divider()

        # 4. LangGraph Checkpoint Store
        check_comp = components.get("checkpointer", {})
        check_status = check_comp.get("status", "error")
        if check_status == "ready":
            st.markdown(
                "**💾 SQLite Checkpointer:** :green[Ready]  \n"
                "*State Store:* `data/checkpoints.sqlite`"
            )
        else:
            err = check_comp.get("error", "Uninitialized")
            st.markdown(f"**💾 SQLite Checkpointer:** :red[{err}]")

        st.divider()

        # Refresh diagnostics button
        col_btn, col_time = st.columns([1, 1])
        with col_btn:
            if st.button("🔄 Refresh", key="refresh_health_status", width="stretch"):
                st.session_state["system_health"] = get_system_health()
                st.rerun()
        with col_time:
            ts = health.get("timestamp", "")
            if ts:
                # Display compact time
                time_str = ts.split("T")[-1][:8] if "T" in ts else ts
                st.caption(f"Checked at `{time_str}` UTC")
