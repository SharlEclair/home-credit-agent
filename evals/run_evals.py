import os
from pathlib import Path
from dotenv import load_dotenv

# Explicitly load environment variables from .env
load_dotenv()

import json
import sys
import uuid
import asyncio
import duckdb
import pandas as pd
from rich.console import Console
from rich.table import Table

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from agent.graph import create_graph, DB_PATH
from evals.verify_benchmark import compare_dataframes, WAREHOUSE_DIR, DUCKDB_PATH

# Ensure checkpoint directories exist for fresh clones
os.makedirs(Path("data/checkpoints"), exist_ok=True)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

console = Console()
BENCHMARK_JSON_PATH = Path(__file__).resolve().parent / "benchmark_queries.json"

async def run_query(query: str, max_retries: int) -> dict:
    """Runs a query through the graph asynchronously."""
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id, "max_retries": max_retries}}
    
    state_input = {
        "user_query": query,
        "messages": [("user", query)],
        "retry_count": 0
    }
    
    async with AsyncSqliteSaver.from_conn_string(str(DB_PATH)) as memory:
        graph_app = create_graph(memory)
        result = await graph_app.ainvoke(state_input, config=config)
    return result

def get_df_from_sql(sql: str) -> pd.DataFrame:
    """Extracts dataframe from SQL directly to bypass the state truncation."""
    if not sql:
        return pd.DataFrame()
        
    warehouse_abs_path = WAREHOUSE_DIR.resolve().as_posix()
    con = duckdb.connect(
        str(DUCKDB_PATH),
        read_only=True,
        config={"file_search_path": warehouse_abs_path}
    )
    
    try:
        return con.execute(sql).fetchdf()
    finally:
        con.close()

async def main():
    if not BENCHMARK_JSON_PATH.exists():
        console.print("[bold red]Benchmark JSON file not found[/bold red]")
        sys.exit(1)
        
    with open(BENCHMARK_JSON_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f)
        
    table = Table(title="Empirical Evaluation: Zero-Shot vs Self-Healing", border_style="cyan")
    table.add_column("ID", style="bold yellow")
    table.add_column("Category", style="cyan")
    table.add_column("Zero-Shot", justify="center")
    table.add_column("Self-Healing", justify="center")
    table.add_column("Retries", justify="center")
    
    console.print(f"\n[bold cyan]Evaluating {len(queries)} queries asynchronously...[/bold cyan]\n")
    
    zero_shot_passes = 0
    self_healing_passes = 0
    
    for q in queries:
        qid = q["id"]
        category = q["category"]
        ground_truth_sql = q["ground_truth_sql"]
        user_query = q["query"]
        
        gt_df = get_df_from_sql(ground_truth_sql)
        
        # Mode A: Zero-Shot
        zs_result = await run_query(user_query, max_retries=0)
        zs_sql = zs_result.get("sql_draft")
        
        if not zs_sql:
            zs_status = "[red]FAIL (No SQL generated)[/red]"
        else:
            try:
                zs_df = get_df_from_sql(zs_sql)
                zs_match, _ = compare_dataframes(zs_df, gt_df)
                if zs_match:
                    zero_shot_passes += 1
                    zs_status = "[green]PASS[/green]"
                else:
                    zs_status = "[red]FAIL[/red]"
            except Exception as e:
                zs_status = "[red]FAIL (Final SQL Invalid)[/red]"
            
        # Mode B: Self-Healing
        sh_result = await run_query(user_query, max_retries=3)
        sh_sql = sh_result.get("sql_draft")
        sh_retries = sh_result.get("retry_count", 0)
        
        if not sh_sql:
            sh_status = "[red]FAIL (No SQL generated)[/red]"
        else:
            try:
                sh_df = get_df_from_sql(sh_sql)
                sh_match, _ = compare_dataframes(sh_df, gt_df)
                if sh_match:
                    self_healing_passes += 1
                    sh_status = "[green]PASS[/green]"
                else:
                    sh_status = "[red]FAIL[/red]"
            except Exception as e:
                sh_status = "[red]FAIL (Final SQL Invalid)[/red]"
            
        table.add_row(qid, category, zs_status, sh_status, str(sh_retries))
        
    console.print(table)
    
    console.print(f"\n[bold]Zero-Shot Accuracy:[/bold] {zero_shot_passes}/{len(queries)} ({(zero_shot_passes/len(queries))*100:.1f}%)")
    console.print(f"[bold]Self-Healing Accuracy:[/bold] {self_healing_passes}/{len(queries)} ({(self_healing_passes/len(queries))*100:.1f}%)")
    
if __name__ == "__main__":
    asyncio.run(main())
