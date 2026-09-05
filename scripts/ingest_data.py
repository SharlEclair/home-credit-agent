"""
Data Ingestion & Warehouse Pipeline for Home Credit Default Risk.

Architectural Directives:
1. Scope: Strictly the core 3 tables (application_train, bureau, previous_application)
   and HomeCredit_columns_description.csv.
2. Subsetting: Sample exactly 20,000 SK_ID_CURR from application_train using valid DuckDB
   reservoir sampling: USING SAMPLE reservoir(20000 ROWS) REPEATABLE (42).
3. Zero-Copy Ingestion: Stream directly via DuckDB COPY with sample_size=-1 to prevent
   in-memory Pandas bottlenecks and type-inference crashes.
4. Persistent Views: Create SQL VIEWs in ./data/warehouse/home_credit.duckdb using exact
   raw table names pointing to relative Parquet files.
5. ChromaDB Embeddings: Embed normalized column descriptions into ./data/chroma_db using
   SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2") with strict metadata.
"""

from pathlib import Path
import sys
from dotenv import load_dotenv

# Explicitly load environment variables from .env
load_dotenv()

import duckdb
import pandas as pd
from rich.console import Console
from rich.panel import Panel

console = Console()

# Resolve absolute workspace paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
CHROMA_DIR = DATA_DIR / "chroma_db"
DUCKDB_PATH = WAREHOUSE_DIR / "home_credit.duckdb"

# Core table mapping for data dictionary normalization
TABLE_MAPPING = {
    "application_{train|test}.csv": "application_train",
    "bureau.csv": "bureau",
    "previous_application.csv": "previous_application",
}


def check_prerequisites() -> None:
    """Verify raw CSV files exist before beginning ingestion."""
    required_files = [
        RAW_DIR / "application_train.csv",
        RAW_DIR / "bureau.csv",
        RAW_DIR / "previous_application.csv",
        RAW_DIR / "HomeCredit_columns_description.csv",
    ]
    missing = [f.name for f in required_files if not f.exists()]
    if missing:
        console.print(f"[bold red]Error: Missing raw CSV files in {RAW_DIR}: {missing}[/bold red]")
        sys.exit(1)
    console.print("[bold green]All required raw CSV files verified.[/bold green]")


def ingest_and_subset_data() -> None:
    """Sample application_train and export filtered core tables to ZSTD-compressed Parquet."""
    WAREHOUSE_DIR.mkdir(parents=True, exist_ok=True)

    app_train_csv = (RAW_DIR / "application_train.csv").as_posix()
    bureau_csv = (RAW_DIR / "bureau.csv").as_posix()
    prev_app_csv = (RAW_DIR / "previous_application.csv").as_posix()

    app_train_parquet = (WAREHOUSE_DIR / "application_train.parquet").as_posix()
    bureau_parquet = (WAREHOUSE_DIR / "bureau.parquet").as_posix()
    prev_app_parquet = (WAREHOUSE_DIR / "previous_application.parquet").as_posix()

    console.print("\n[bold cyan]Starting DuckDB Zero-Copy Ingestion & Subsetting...[/bold cyan]")

    # Create temporary in-memory DuckDB connection for high-speed transformation
    warehouse_abs_path = WAREHOUSE_DIR.resolve().as_posix()
    con = duckdb.connect(config={"file_search_path": warehouse_abs_path})

    try:
        # Step 1: Read application_train once into a temp table with exact 20,000 reservoir sample
        console.print("[yellow]Sampling 20,000 rows from application_train.csv...[/yellow]")
        con.execute(f"""
            CREATE TEMP TABLE sampled_application_train AS
            SELECT * FROM read_csv_auto('{app_train_csv}', sample_size=-1)
            USING SAMPLE reservoir(20000 ROWS) REPEATABLE (42);
        """)

        # Step 2: Export sampled application_train directly to compressed Parquet
        console.print(f"[yellow]Exporting sampled application_train to {app_train_parquet}...[/yellow]")
        con.execute(f"""
            COPY sampled_application_train
            TO '{app_train_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)

        # Step 3: Stream & filter bureau.csv against sampled SK_ID_CURR
        console.print(f"[yellow]Filtering and exporting bureau.csv to {bureau_parquet}...[/yellow]")
        con.execute(f"""
            COPY (
                SELECT * FROM read_csv_auto('{bureau_csv}', sample_size=-1)
                WHERE SK_ID_CURR IN (SELECT SK_ID_CURR FROM sampled_application_train)
            ) TO '{bureau_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)

        # Step 4: Stream & filter previous_application.csv against sampled SK_ID_CURR
        console.print(f"[yellow]Filtering and exporting previous_application.csv to {prev_app_parquet}...[/yellow]")
        con.execute(f"""
            COPY (
                SELECT * FROM read_csv_auto('{prev_app_csv}', sample_size=-1)
                WHERE SK_ID_CURR IN (SELECT SK_ID_CURR FROM sampled_application_train)
            ) TO '{prev_app_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)

        console.print("[bold green]Parquet export completed successfully with ZSTD compression.[/bold green]")
    finally:
        con.close()


def create_persistent_views() -> None:
    """Create persistent DuckDB SQL views pointing to relative Parquet files."""
    console.print(f"\n[bold cyan]Creating persistent SQL Views in {DUCKDB_PATH}...[/bold cyan]")

    # Remove existing DB file to avoid stale catalog state if re-running
    if DUCKDB_PATH.exists():
        DUCKDB_PATH.unlink()

    # Open persistent DuckDB file for catalog creation
    warehouse_abs_path = WAREHOUSE_DIR.resolve().as_posix()
    con = duckdb.connect(str(DUCKDB_PATH), config={"file_search_path": warehouse_abs_path})
    try:
        # Create views matching exact table names using relative filenames
        con.execute("CREATE OR REPLACE VIEW application_train AS SELECT * FROM read_parquet('application_train.parquet');")
        con.execute("CREATE OR REPLACE VIEW bureau AS SELECT * FROM read_parquet('bureau.parquet');")
        con.execute("CREATE OR REPLACE VIEW previous_application AS SELECT * FROM read_parquet('previous_application.parquet');")
        console.print("[bold green]Created SQL VIEWs: application_train, bureau, previous_application.[/bold green]")
    finally:
        con.close()

    # Test read-only connection with file_search_path config dictionary (as required by sandbox)
    warehouse_abs_path = WAREHOUSE_DIR.resolve().as_posix()
    test_con = duckdb.connect(
        str(DUCKDB_PATH),
        read_only=True,
        config={"file_search_path": warehouse_abs_path}
    )
    try:
        app_count = test_con.execute("SELECT COUNT(*), COUNT(DISTINCT SK_ID_CURR) FROM application_train;").fetchone()
        bureau_count = test_con.execute("SELECT COUNT(*) FROM bureau;").fetchone()
        prev_count = test_con.execute("SELECT COUNT(*) FROM previous_application;").fetchone()

        console.print(Panel.fit(
            f"[bold]Validation via Read-Only Connection:[/bold]\n"
            f"• application_train: {app_count[0]} rows ({app_count[1]} unique SK_ID_CURR)\n"
            f"• bureau: {bureau_count[0]} rows\n"
            f"• previous_application: {prev_count[0]} rows",
            title="DuckDB Warehouse Summary",
            border_style="green"
        ))

        assert app_count[1] == 20000, f"Expected exactly 20,000 distinct SK_ID_CURR, found {app_count[1]}"
    finally:
        test_con.close()


def embed_columns_to_chromadb() -> None:
    """Parse data dictionary, normalize table names, and index in ChromaDB."""
    console.print(f"\n[bold cyan]Embedding Data Dictionary into ChromaDB ({CHROMA_DIR})...[/bold cyan]")
    import shutil
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    desc_csv_path = RAW_DIR / "HomeCredit_columns_description.csv"
    # Explicit ISO-8859-1 encoding to prevent Kaggle non-UTF8 crash
    df_desc = pd.read_csv(desc_csv_path, encoding="ISO-8859-1")

    # Clean and filter dataframe
    # Filter strictly to our 3 core tables to prevent scope leakage
    df_filtered = df_desc[df_desc["Table"].isin(TABLE_MAPPING.keys())].copy()
    df_filtered["normalized_table"] = df_filtered["Table"].map(TABLE_MAPPING)

    console.print(f"[yellow]Filtered {len(df_filtered)} column descriptions across 3 core tables.[/yellow]")

    # Lazy import chromadb to avoid overhead if early stages fail
    import chromadb
    from chromadb.utils import embedding_functions

    # Explicitly configure SentenceTransformerEmbeddingFunction with pinned model
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    # Persistent ChromaDB client
    client = chromadb.PersistentClient(path=str(CHROMA_DIR.resolve()))

    # Delete existing collection if re-running
    collection_name = "home_credit_columns"
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}
    )

    documents = []
    metadatas = []
    ids = []

    for idx, row in df_filtered.iterrows():
        col_name = str(row["Row"]).strip() if pd.notna(row["Row"]) else ""
        description = str(row["Description"]).strip() if pd.notna(row["Description"]) else ""
        table_name = str(row["normalized_table"]).strip()
        special_notes = str(row["Special"]).strip() if ("Special" in row and pd.notna(row["Special"])) else ""

        # Rich document text capturing both lexical and semantic features
        doc_text = f"Column: {col_name} - Description: {description}"
        if special_notes:
            doc_text += f" (Special: {special_notes})"

        metadata = {
            "table_name": table_name,
            "column_name": col_name,
            "special_notes": special_notes,
        }

        # Unique identifier per table.column
        doc_id = f"{table_name}::{col_name}::{idx}"

        documents.append(doc_text)
        metadatas.append(metadata)
        ids.append(doc_id)

    # Upsert in batches of 100
    batch_size = 100
    for i in range(0, len(documents), batch_size):
        end_idx = min(i + batch_size, len(documents))
        collection.add(
            ids=ids[i:end_idx],
            documents=documents[i:end_idx],
            metadatas=metadatas[i:end_idx],
        )

    console.print(f"[bold green]Successfully indexed {collection.count()} columns in ChromaDB collection '{collection_name}'.[/bold green]")


def main() -> None:
    console.print(Panel.fit(
        "[bold cyan]Home Credit Agent - Phase 1 Data Ingestion Pipeline[/bold cyan]\n"
        "• Scope: application_train, bureau, previous_application\n"
        "• Sample: 20,000 SK_ID_CURR (Reservoir seed 42)\n"
        "• Zero-copy Parquet + DuckDB relative VIEWs\n"
        "• ChromaDB all-MiniLM-L6-v2 embeddings",
        border_style="cyan"
    ))
    check_prerequisites()
    ingest_and_subset_data()
    create_persistent_views()
    embed_columns_to_chromadb()
    console.print("\n[bold green]Phase 1 Ingestion Pipeline execution completed successfully![/bold green]\n")


if __name__ == "__main__":
    main()
