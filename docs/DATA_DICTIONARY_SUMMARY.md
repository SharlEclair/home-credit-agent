# Data Engineering & Subsetting Logic

We are using the Kaggle Home Credit Default Risk dataset. The CSVs are massive, so the ingestion script must create a statistically sound local DuckDB subset.

## Tables to Process
1.  **application_train.csv**: Granularity is 1 row per current loan (`SK_ID_CURR`). Contains `TARGET` (1 = default, 0 = paid).
2.  **previous_application.csv**: Granularity is multiple rows per client (historical loans). Joins to `application_train` via `SK_ID_CURR`.
3.  **bureau.csv**: Granularity is multiple rows per client (loans with other institutions). Joins via `SK_ID_CURR`.
4.  **HomeCredit_columns_description.csv**: The data dictionary.

## Subsetting Rule (Crucial!)
When writing the data ingestion script, do NOT just take a random 20,000 rows from each table independently. You must:
1. Sample exactly 20,000 random `SK_ID_CURR` IDs from `application_train.csv`.
2. Filter `bureau.csv` and `previous_application.csv` to ONLY include rows where `SK_ID_CURR` exists in your sampled list.
3. Save these three filtered subsets as compressed `.parquet` files in `./data/warehouse/`.
4. Initialize a persistent DuckDB file at `./data/warehouse/home_credit.duckdb` and execute `CREATE VIEW` statements that point to the Parquet files (e.g., `CREATE VIEW application_train AS SELECT * FROM './data/warehouse/application_train.parquet'`).

## ChromaDB Setup
The ingestion script must embed the `HomeCredit_columns_description.csv` into a ChromaDB collection and persist it to `./data/chroma_db`. Use a local sentence-transformer model (e.g., `all-MiniLM-L6-v2`) to save API costs.