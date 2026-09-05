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

from agent.graph import create_graph, DB_PATH
from api.schemas import QueryRequest, ResumeRequest, ErrorEvent, FinalResultEvent

# Ensure checkpoint directories exist for fresh clones
os.makedirs(Path("data/checkpoints"), exist_ok=True)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Home Credit Agent API")

@app.post("/query")
async def query_agent(request: QueryRequest):
    config = {"configurable": {"thread_id": request.thread_id}}
    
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
                        sql_draft=state.values.get("sql_draft")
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
    config = {"configurable": {"thread_id": request.thread_id}}
    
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
                        sql_draft=state.values.get("sql_draft")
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
