"""
Benchmark Verification Harness for Home Credit Agent.

Verifies that the ground_truth_sql queries in evals/benchmark_queries.json:
1. Are syntactically valid in DuckDB.
2. Execute against the warehouse subset error-free.
3. Return non-empty datasets (> 0 rows).
4. Provides a reusable compare_dataframes function implementing positional,
   permutation-invariant, and tolerance-aware Execution Accuracy (EX) checks.
"""

from pathlib import Path
import json
import sys
import duckdb
import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

# Resolve workspace paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
DUCKDB_PATH = WAREHOUSE_DIR / "home_credit.duckdb"
BENCHMARK_JSON_PATH = BASE_DIR / "evals" / "benchmark_queries.json"


def check_preflight_warehouse() -> None:
    """Pre-flight check: Ensure DuckDB warehouse and Parquet files exist."""
    required_files = [
        DUCKDB_PATH,
        WAREHOUSE_DIR / "application_train.parquet",
        WAREHOUSE_DIR / "bureau.parquet",
        WAREHOUSE_DIR / "previous_application.parquet",
    ]
    missing = [f.name for f in required_files if not f.exists()]
    if missing:
        console.print(Panel.fit(
            f"[bold red]Pre-Flight Error: Missing warehouse files in {WAREHOUSE_DIR}:[/bold red]\n"
            f"Missing items: {missing}\n\n"
            f"[bold yellow]Please run the ingestion script first to prepare the warehouse:[/bold yellow]\n"
            f"  [cyan]python scripts/ingest_data.py[/cyan]",
            title="Warehouse Not Found",
            border_style="red"
        ))
        sys.exit(1)


def compare_dataframes(
    df_candidate: pd.DataFrame,
    df_ground_truth: pd.DataFrame,
    atol: float = 1e-2,
    rtol: float = 1e-3,
) -> tuple[bool, str]:
    """
    Positional/Value-based comparison for Execution Accuracy (EX).

    Robust to:
    - Column alias differences (e.g., 'avg_credit' vs 'AVG(AMT_CREDIT)')
    - Row permutation / non-deterministic ordering
    - Floating point rounding differences
    """
    # 1. Shape comparison
    if df_candidate.shape != df_ground_truth.shape:
        return (
            False,
            f"Shape mismatch: Candidate has shape {df_candidate.shape}, "
            f"Ground Truth has shape {df_ground_truth.shape}",
        )

    if len(df_ground_truth) == 0:
        return True, "Both DataFrames are empty"

    # 2. Normalize by positional indexing (or align by name if column names match)
    cand_cols_clean = [c.lower().strip() for c in df_candidate.columns]
    gt_cols_clean = [c.lower().strip() for c in df_ground_truth.columns]
    if set(cand_cols_clean) == set(gt_cols_clean) and len(cand_cols_clean) == len(df_candidate.columns):
        mapping = {c.lower().strip(): c for c in df_candidate.columns}
        cand = df_candidate[[mapping[c] for c in gt_cols_clean]].copy()
        gt = df_ground_truth.copy()
    else:
        cand = df_candidate.copy()
        gt = df_ground_truth.copy()

    col_names = [f"col_{i}" for i in range(gt.shape[1])]
    cand.columns = col_names
    gt.columns = col_names

    # 3. Sort both DataFrames across all columns to be permutation-invariant
    try:
        cand_sorted = cand.sort_values(by=col_names).reset_index(drop=True)
        gt_sorted = gt.sort_values(by=col_names).reset_index(drop=True)
    except Exception:
        # Fallback if unorderable types exist
        cand_sorted = cand.reset_index(drop=True)
        gt_sorted = gt.reset_index(drop=True)

    # 4. Value-wise comparison per column
    for col in col_names:
        c_series = cand_sorted[col]
        g_series = gt_sorted[col]

        # Handle numeric columns with floating point tolerances
        if pd.api.types.is_numeric_dtype(g_series) or pd.api.types.is_numeric_dtype(c_series):
            try:
                c_num = pd.to_numeric(c_series, errors="coerce").to_numpy(dtype=float)
                g_num = pd.to_numeric(g_series, errors="coerce").to_numpy(dtype=float)

                # Both NaN at same positions
                nan_mask_match = np.isnan(c_num) == np.isnan(g_num)
                if not nan_mask_match.all():
                    return False, f"Null value mismatch in column {col}"

                # Compare non-NaN values
                valid = ~np.isnan(g_num)
                if not np.isclose(c_num[valid], g_num[valid], atol=atol, rtol=rtol).all():
                    return False, f"Numeric tolerance exceeded in column {col}"
            except Exception as e:
                return False, f"Numeric comparison failed in column {col}: {e}"
        else:
            # String / categorical comparison
            c_str = c_series.astype(str).str.strip().str.lower()
            g_str = g_series.astype(str).str.strip().str.lower()
            if not (c_str == g_str).all():
                return False, f"Categorical/Text mismatch in column {col}"

    return True, "DataFrames match"


def run_benchmark_verification() -> bool:
    """Execute all benchmark queries against DuckDB and print rich summary."""
    check_preflight_warehouse()

    if not BENCHMARK_JSON_PATH.exists():
        console.print(f"[bold red]Benchmark JSON file not found at {BENCHMARK_JSON_PATH}[/bold red]")
        sys.exit(1)

    with open(BENCHMARK_JSON_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f)

    warehouse_abs_path = WAREHOUSE_DIR.resolve().as_posix()

    # Connect to DuckDB with read_only=True and file_search_path config dictionary
    con = duckdb.connect(
        str(DUCKDB_PATH),
        read_only=True,
        config={"file_search_path": warehouse_abs_path},
    )

    table = Table(title="Benchmark Ground-Truth Verification", border_style="cyan")
    table.add_column("ID", style="bold yellow", width=10)
    table.add_column("Category", style="cyan", width=22)
    table.add_column("Rows", justify="right", style="green", width=8)
    table.add_column("Cols", justify="right", style="green", width=6)
    table.add_column("Status", style="bold", width=12)

    all_passed = True

    console.print(f"\n[bold cyan]Executing {len(queries)} Ground-Truth Queries against DuckDB Warehouse...[/bold cyan]\n")

    try:
        for q in queries:
            qid = q["id"]
            category = q["category"]
            sql = q["ground_truth_sql"]

            try:
                df = con.execute(sql).fetchdf()
                rows = len(df)
                cols = len(df.columns)

                if rows > 0:
                    status = "[green][PASS][/green]"
                    # Self-test the comparison function against itself
                    match, reason = compare_dataframes(df, df)
                    if not match:
                        status = f"[red]FAIL: {reason}[/red]"
                        all_passed = False
                else:
                    status = "[red]FAIL: 0 Rows[/red]"
                    all_passed = False

                table.add_row(qid, category, str(rows), str(cols), status)

            except Exception as exc:
                all_passed = False
                table.add_row(qid, category, "0", "0", f"[red]ERROR: {type(exc).__name__}[/red]")
                console.print(f"[red]Error on {qid}: {exc}[/red]")
    finally:
        con.close()

    console.print(table)

    if all_passed:
        console.print("\n[bold green]All benchmark queries executed successfully with non-empty datasets![/bold green]\n")
    else:
        console.print("\n[bold red]One or more benchmark queries failed verification.[/bold red]\n")

    return all_passed


if __name__ == "__main__":
    success = run_benchmark_verification()
    sys.exit(0 if success else 1)
