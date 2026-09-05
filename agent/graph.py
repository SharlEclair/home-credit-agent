import sqlite3
from pathlib import Path
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agent.state import AgentState
from agent.nodes.router import router_node
from agent.nodes.schema_retriever import schema_retriever_node
from agent.nodes.sql_generator import sql_generator_node
from agent.nodes.fallback_sql_generator import fallback_sql_generator_node
from agent.nodes.sandbox import sandbox_node
from agent.nodes.synthesizer import synthesizer_node
from agent.nodes.validator import validator_node
from agent.edges.routing import route_after_router, route_after_sandbox, route_after_validator

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "checkpoints.sqlite"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

def create_graph(checkpointer=None):
    builder = StateGraph(AgentState)
    
    # Add Nodes
    builder.add_node("router", router_node)
    builder.add_node("schema_retriever", schema_retriever_node)
    builder.add_node("sql_generator", sql_generator_node)
    builder.add_node("fallback_sql_generator", fallback_sql_generator_node)
    builder.add_node("sandbox", sandbox_node)
    builder.add_node("validator", validator_node)
    builder.add_node("synthesizer", synthesizer_node)
    
    # Set Entry Point
    builder.set_entry_point("router")
    
    # Add Edges
    builder.add_conditional_edges(
        "router",
        route_after_router,
        {"schema_retriever": "schema_retriever", END: END}
    )
    
    builder.add_edge("schema_retriever", "sql_generator")
    builder.add_edge("sql_generator", "sandbox")
    builder.add_edge("fallback_sql_generator", "sandbox")
    
    builder.add_conditional_edges(
        "sandbox",
        route_after_sandbox,
        {
            "sql_generator": "sql_generator", 
            "fallback_sql_generator": "fallback_sql_generator",
            "validator": "validator",
            "synthesizer": "synthesizer"
        }
    )
    
    builder.add_conditional_edges(
        "validator",
        route_after_validator,
        {
            "sql_generator": "sql_generator",
            "fallback_sql_generator": "fallback_sql_generator",
            "synthesizer": "synthesizer"
        }
    )
    
    builder.add_edge("synthesizer", END)
    
    return builder.compile(checkpointer=checkpointer)
