import time
from pathlib import Path
from typing import Dict, Any, Optional
from langchain_core.runnables.config import RunnableConfig
import chromadb
from chromadb.utils import embedding_functions
from agent.state import AgentState

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

def schema_retriever_node(state: AgentState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """Retrieves relevant columns from ChromaDB and builds a DDL representation."""
    start_time = time.perf_counter()
    query = state["user_query"]
    
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR.resolve()))
    
    try:
        collection = client.get_collection(name="home_credit_columns", embedding_function=ef)
    except Exception as e:
        latency_ms = round((time.perf_counter() - start_time) * 1000)
        return {
            "table_schemas": f"Error: ChromaDB collection not found. {e}",
            "trace_metrics": [{
                "node": "schema_retriever",
                "model": "all-MiniLM-L6-v2 (ChromaDB)",
                "latency_ms": latency_ms
            }]
        }
    
    # Retrieve top 30 relevant columns to ensure broad context
    results = collection.query(
        query_texts=[query],
        n_results=30
    )
    
    # Group by table name
    table_to_cols = {}
    if results and results["metadatas"] and results["metadatas"][0]:
        for i, meta in enumerate(results["metadatas"][0]):
            table = str(meta.get("table_name", "unknown"))
            col = str(meta.get("column_name", "unknown"))
            # The document is already rich, let's just use it as a comment
            doc = str(results["documents"][0][i]).replace("\n", " ")
            
            if table not in table_to_cols:
                table_to_cols[table] = []
            # SQL column definition with comment
            table_to_cols[table].append(f"    {col} VARCHAR, -- {doc}")
            
    # Assemble structured DDL strings
    ddl_chunks = []
    for table, cols in table_to_cols.items():
        ddl_chunks.append(f"CREATE TABLE {table} (\n" + ",\n".join(cols) + "\n);")
        
    table_schemas = "\n\n".join(ddl_chunks)
    
    if not table_schemas:
        table_schemas = "No relevant tables found."
        
    latency_ms = round((time.perf_counter() - start_time) * 1000)
    return {
        "table_schemas": table_schemas,
        "trace_metrics": [{
            "node": "schema_retriever",
            "model": "all-MiniLM-L6-v2 (ChromaDB)",
            "latency_ms": latency_ms
        }]
    }
