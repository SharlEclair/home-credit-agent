import os
from pathlib import Path
from dotenv import load_dotenv

# Explicitly load environment variables from .env on startup
load_dotenv()

import json
import traceback
from fastapi import FastAPI
from sse_starlette.sse import EventSourceResponse
from langgraph.types import Command
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

import duckdb
import chromadb
import datetime
from agent.graph import create_graph, DB_PATH
from agent.llm_factory import _get_api_key
from api.schemas import QueryRequest, ResumeRequest, ErrorEvent, FinalResultEvent

# Ensure checkpoint directories exist for fresh clones
os.makedirs(Path("data/checkpoints"), exist_ok=True)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Home Credit Agent API")

@app.get("/health")
async def health_check():
    """Returns detailed real-time health metrics of all core platform services."""
    components = {}
    is_healthy = True

    # 1. DuckDB Warehouse Health
    try:
        warehouse_path = Path("data/warehouse/home_credit.duckdb").resolve()
        if warehouse_path.exists():
            con = duckdb.connect(str(warehouse_path), read_only=True)
            tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
            con.close()
            components["duckdb"] = {
                "status": "connected",
                "tables": tables,
                "path": str(warehouse_path.as_posix())
            }
        else:
            is_healthy = False
            components["duckdb"] = {"status": "error", "error": "Database file not found"}
    except Exception as e:
        is_healthy = False
        components["duckdb"] = {"status": "error", "error": str(e)}

    # 2. ChromaDB Vector Store Health
    try:
        chroma_path = Path("data/chroma_db").resolve()
        if chroma_path.exists():
            client = chromadb.PersistentClient(path=str(chroma_path))
            collections = [c.name for c in client.list_collections()]
            components["chromadb"] = {
                "status": "connected",
                "collections": collections,
                "path": str(chroma_path.as_posix())
            }
        else:
            is_healthy = False
            components["chromadb"] = {"status": "error", "error": "ChromaDB directory not found"}
    except Exception as e:
        is_healthy = False
        components["chromadb"] = {"status": "error", "error": str(e)}

    # 3. Gemini API Authentication Health
    try:
        api_key = _get_api_key()
        if not api_key:
            is_healthy = False
            components["gemini_api"] = {"status": "missing", "error": "GEMINI_API_KEY is not configured"}
        else:
            components["gemini_api"] = {
                "status": "configured",
                "active_key_prefix": f"{api_key[:6]}..."
            }
    except Exception as e:
        is_healthy = False
        components["gemini_api"] = {"status": "error", "error": str(e)}

    # 4. LangGraph Checkpoint Store Health
    try:
        checkpoint_dir = Path("data/checkpoints").resolve()
        components["checkpointer"] = {
            "status": "ready" if checkpoint_dir.exists() else "uninitialized",
            "db_path": str(DB_PATH.as_posix())
        }
    except Exception as e:
        is_healthy = False
        components["checkpointer"] = {"status": "error", "error": str(e)}

    return {
        "status": "healthy" if is_healthy else "degraded",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "version": "0.1.0",
        "components": components
    }

@app.post("/query")
async def query_agent(request: QueryRequest):
    config = {
        "configurable": {
            "thread_id": request.thread_id,
            "max_retries": request.max_retries if request.max_retries is not None else 3,
            "model_tier": request.model_tier or "gemini-3.8-flash",
        }
    }
    
    async def sse_generator():
        try:
            async with AsyncSqliteSaver.from_conn_string(str(DB_PATH)) as memory:
                graph_app = create_graph(memory)
                state_input = {
                    "user_query": request.user_query,
                    "messages": [("user", request.user_query)]
                }
                
                # Iterate over the async stream
                async for chunk in graph_app.astream(state_input, config=config, stream_mode="updates"):
                    # Ensure we serialize safely
                    yield {
                        "event": "update",
                        "data": json.dumps(chunk, default=str)
                    }
                
                # Check if we hit an interrupt by inspecting the graph state inside checkpointer context
                state = await graph_app.aget_state(config)
                if state.next:
                    # Graph is paused (interrupted)
                    interrupt_payload = state.tasks[0].interrupts[0].value
                    yield {
                        "event": "interrupt",
                        "data": json.dumps(interrupt_payload, default=str)
                    }
                else:
                    # Graph is finished
                    final_data = FinalResultEvent(
                        summary=state.values.get("summary", "No summary generated."),
                        plotly_json=state.values.get("plotly_json"),
                        final_dataframe=state.values.get("final_dataframe"),
                        sql_draft=state.values.get("sql_draft"),
                        sql_draft_history=state.values.get("sql_draft_history", []),
                        recommended_chart_type=state.values.get("recommended_chart_type"),
                        chart_x=state.values.get("chart_x"),
                        chart_y=state.values.get("chart_y"),
                        trace_metrics=state.values.get("trace_metrics", [])
                    )
                    yield {
                        "event": "final_result",
                        "data": final_data.model_dump_json()
                    }
        except Exception as e:
            # Catch unhandled exceptions to prevent silent stream death
            error_payload = ErrorEvent(error=str(e), details=traceback.format_exc())
            yield {
                "event": "error",
                "data": error_payload.model_dump_json()
            }
            
    return EventSourceResponse(sse_generator())

@app.post("/resume")
async def resume_agent(request: ResumeRequest):
    config = {
        "configurable": {
            "thread_id": request.thread_id,
            "max_retries": request.max_retries if request.max_retries is not None else 3,
            "model_tier": request.model_tier or "gemini-3.8-flash",
        }
    }
    
    async def sse_generator():
        try:
            async with AsyncSqliteSaver.from_conn_string(str(DB_PATH)) as memory:
                graph_app = create_graph(memory)
                # Resume the graph using the user's response
                resume_command = Command(resume=request.user_response)
                
                async for chunk in graph_app.astream(resume_command, config=config, stream_mode="updates"):
                    yield {
                        "event": "update",
                        "data": json.dumps(chunk, default=str)
                    }
                
                # Check if we hit another interrupt
                state = await graph_app.aget_state(config)
                if state.next:
                    interrupt_payload = state.tasks[0].interrupts[0].value
                    yield {
                        "event": "interrupt",
                        "data": json.dumps(interrupt_payload, default=str)
                    }
                else:
                    final_data = FinalResultEvent(
                        summary=state.values.get("summary", "No summary generated."),
                        plotly_json=state.values.get("plotly_json"),
                        final_dataframe=state.values.get("final_dataframe"),
                        sql_draft=state.values.get("sql_draft"),
                        sql_draft_history=state.values.get("sql_draft_history", []),
                        recommended_chart_type=state.values.get("recommended_chart_type"),
                        chart_x=state.values.get("chart_x"),
                        chart_y=state.values.get("chart_y"),
                        trace_metrics=state.values.get("trace_metrics", [])
                    )
                    yield {
                        "event": "final_result",
                        "data": final_data.model_dump_json()
                    }
        except Exception as e:
            error_payload = ErrorEvent(error=str(e), details=traceback.format_exc())
            yield {
                "event": "error",
                "data": error_payload.model_dump_json()
            }
            
    return EventSourceResponse(sse_generator())
