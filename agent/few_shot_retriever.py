"""Few-Shot Golden Queries RAG for Home Credit Agent.

Indexes curated, enterprise-grade DuckDB SQL exemplars into ChromaDB and
retrieves the top-k most semantically relevant patterns (CTE pre-aggregations,
window rankings, default rate formulas) to guide sql_generator_node.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.utils import embedding_functions

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
COLLECTION_NAME = "home_credit_golden_queries"

GOLDEN_QUERIES: List[Dict[str, str]] = [
    {
        "id": "golden_default_rate_education",
        "question": "What is the default rate and client count by education level?",
        "technique": "Percentage aggregation with NULL safety and rounding",
        "sql": """SELECT 
    NAME_EDUCATION_TYPE,
    COUNT(*) AS total_clients,
    SUM(TARGET) AS default_clients,
    ROUND(AVG(TARGET) * 100.0, 2) AS default_rate_pct
FROM application_train
GROUP BY NAME_EDUCATION_TYPE
ORDER BY default_rate_pct DESC;""",
        "explanation": "Calculates default rate as an explicit percentage (AVG * 100.0) rounded to 2 decimals alongside raw counts."
    },
    {
        "id": "golden_top_default_credit",
        "question": "Show me the top 5 highest credit amounts for clients who defaulted",
        "technique": "Top-N entity ranking with explicit ORDER BY, LIMIT, and identifier selection",
        "sql": """SELECT 
    SK_ID_CURR,
    AMT_CREDIT,
    AMT_INCOME_TOTAL,
    NAME_CONTRACT_TYPE
FROM application_train
WHERE TARGET = 1
ORDER BY AMT_CREDIT DESC
LIMIT 5;""",
        "explanation": "Pulls top 5 entity records filtering for defaulted clients (TARGET = 1) selecting key identifiers."
    },
    {
        "id": "golden_bureau_active_debt_cte",
        "question": "What is the average total active debt from credit bureau per client by target status?",
        "technique": "CTE Anti-Fanout Join: Pre-aggregates 1-to-many child table before joining",
        "sql": """WITH bureau_agg AS (
    SELECT 
        SK_ID_CURR,
        SUM(AMT_CREDIT_SUM_DEBT) AS total_active_debt,
        COUNT(*) AS active_credit_count
    FROM bureau
    WHERE CREDIT_ACTIVE = 'Active'
    GROUP BY SK_ID_CURR
)
SELECT 
    a.TARGET,
    ROUND(AVG(b.total_active_debt), 2) AS avg_active_debt,
    ROUND(AVG(b.active_credit_count), 2) AS avg_active_credit_count,
    COUNT(a.SK_ID_CURR) AS client_count
FROM application_train a
INNER JOIN bureau_agg b ON a.SK_ID_CURR = b.SK_ID_CURR
GROUP BY a.TARGET
ORDER BY a.TARGET ASC;""",
        "explanation": "Prevents Cartesian row explosion when joining bureau to application_train by pre-aggregating inside a CTE."
    },
    {
        "id": "golden_prev_app_approval_ratio",
        "question": "Compare the average number of previously approved versus refused loans for defaulters versus non-defaulters",
        "technique": "Conditional aggregation in CTE joined to parent table",
        "sql": """WITH prev_agg AS (
    SELECT 
        SK_ID_CURR,
        COUNT(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 END) AS approved_count,
        COUNT(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1 END) AS refused_count
    FROM previous_application
    GROUP BY SK_ID_CURR
)
SELECT 
    a.TARGET,
    ROUND(AVG(p.approved_count), 2) AS avg_approved_loans,
    ROUND(AVG(p.refused_count), 2) AS avg_refused_loans,
    COUNT(*) AS total_clients
FROM application_train a
INNER JOIN prev_agg p ON a.SK_ID_CURR = p.SK_ID_CURR
GROUP BY a.TARGET
ORDER BY a.TARGET ASC;""",
        "explanation": "Uses conditional CASE inside a CTE to aggregate previous application decisions per applicant."
    },
    {
        "id": "golden_overdue_bureau_clients",
        "question": "Find the 5 clients with the highest overdue debt in the credit bureau",
        "technique": "Child table pre-aggregation joined for top-N ranking",
        "sql": """WITH bureau_overdue AS (
    SELECT 
        SK_ID_CURR,
        SUM(AMT_CREDIT_SUM_OVERDUE) AS total_overdue_debt,
        SUM(CNT_CREDIT_PROLONG) AS total_prolongations
    FROM bureau
    WHERE AMT_CREDIT_SUM_OVERDUE > 0
    GROUP BY SK_ID_CURR
)
SELECT 
    a.SK_ID_CURR,
    a.TARGET,
    a.AMT_INCOME_TOTAL,
    b.total_overdue_debt,
    b.total_prolongations
FROM application_train a
INNER JOIN bureau_overdue b ON a.SK_ID_CURR = b.SK_ID_CURR
ORDER BY b.total_overdue_debt DESC
LIMIT 5;""",
        "explanation": "Filters child table for overdue accounts, sums per borrower, and joins to parent table for client metadata."
    },
    {
        "id": "golden_income_credit_ratio_annuity",
        "question": "What is the average income-to-credit ratio and annuity burden across income types?",
        "technique": "Derived metric computation with NULLIF division protection",
        "sql": """SELECT 
    NAME_INCOME_TYPE,
    COUNT(*) AS client_count,
    ROUND(AVG(AMT_INCOME_TOTAL / NULLIF(AMT_CREDIT, 0)), 4) AS avg_income_to_credit_ratio,
    ROUND(AVG(AMT_ANNUITY), 2) AS avg_annuity,
    ROUND(AVG(TARGET) * 100.0, 2) AS default_rate_pct
FROM application_train
GROUP BY NAME_INCOME_TYPE
HAVING COUNT(*) > 100
ORDER BY default_rate_pct DESC;""",
        "explanation": "Safeguards against division by zero using NULLIF and filters small cohorts with HAVING."
    },
    {
        "id": "golden_window_dense_rank_loans",
        "question": "Rank the top 3 highest loans for each contract type",
        "technique": "Window function DENSE_RANK() partition inside CTE",
        "sql": """WITH ranked_loans AS (
    SELECT 
        SK_ID_CURR,
        NAME_CONTRACT_TYPE,
        AMT_CREDIT,
        AMT_INCOME_TOTAL,
        TARGET,
        DENSE_RANK() OVER (PARTITION BY NAME_CONTRACT_TYPE ORDER BY AMT_CREDIT DESC) AS rank_in_type
    FROM application_train
    WHERE AMT_CREDIT IS NOT NULL
)
SELECT 
    SK_ID_CURR,
    NAME_CONTRACT_TYPE,
    AMT_CREDIT,
    AMT_INCOME_TOTAL,
    TARGET,
    rank_in_type
FROM ranked_loans
WHERE rank_in_type <= 3
ORDER BY NAME_CONTRACT_TYPE, rank_in_type;""",
        "explanation": "Uses DENSE_RANK() window function to return top N records within partitioned categories."
    },
    {
        "id": "golden_contract_type_risk_dist",
        "question": "Show the breakdown of contract types comparing bad loans versus good loans",
        "technique": "Descriptive CASE label with categorical distribution",
        "sql": """SELECT 
    CASE WHEN TARGET = 1 THEN 'Default / Bad Loan' ELSE 'Repaid / Good Loan' END AS loan_status,
    NAME_CONTRACT_TYPE,
    COUNT(*) AS total_loans,
    ROUND(AVG(AMT_CREDIT), 2) AS avg_credit_amount
FROM application_train
GROUP BY TARGET, NAME_CONTRACT_TYPE
ORDER BY loan_status, total_loans DESC;""",
        "explanation": "Translates binary TARGET 0/1 into readable business labels for executive charting."
    }
]


def ensure_golden_queries_indexed(client: Optional[chromadb.PersistentClient] = None) -> Any:
    """Initializes or retrieves the golden queries collection in ChromaDB."""
    if client is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(CHROMA_DIR.resolve()))

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    try:
        collection = client.get_collection(name=COLLECTION_NAME, embedding_function=ef)
        if collection.count() >= len(GOLDEN_QUERIES):
            return collection
    except Exception:
        pass

    # Create and populate
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}
    )

    documents = []
    metadatas = []
    ids = []

    for item in GOLDEN_QUERIES:
        doc_text = f"Question: {item['question']}\nTechnique: {item['technique']}\nExplanation: {item['explanation']}"
        documents.append(doc_text)
        metadatas.append({
            "question": item["question"],
            "technique": item["technique"],
            "sql": item["sql"],
            "explanation": item["explanation"]
        })
        ids.append(item["id"])

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    return collection


def retrieve_golden_exemplars(query: str, n_results: int = 2) -> List[Dict[str, str]]:
    """Retrieves top-k most semantically relevant golden queries for user_query."""
    try:
        collection = ensure_golden_queries_indexed()
        results = collection.query(
            query_texts=[query],
            n_results=min(n_results, len(GOLDEN_QUERIES))
        )

        exemplars = []
        if results and results.get("metadatas") and results["metadatas"][0]:
            for meta in results["metadatas"][0]:
                exemplars.append({
                    "question": str(meta.get("question", "")),
                    "technique": str(meta.get("technique", "")),
                    "sql": str(meta.get("sql", "")),
                    "explanation": str(meta.get("explanation", ""))
                })
            return exemplars
    except Exception:
        pass

    # Fallback to first n_results seed queries if ChromaDB query encounters any issue
    return [
        {
            "question": g["question"],
            "technique": g["technique"],
            "sql": g["sql"],
            "explanation": g["explanation"]
        }
        for g in GOLDEN_QUERIES[:n_results]
    ]


def format_golden_exemplars_prompt(exemplars: List[Dict[str, str]]) -> str:
    """Formats retrieved exemplars into an in-context reference section for SQL generation prompt."""
    if not exemplars:
        return ""

    chunks = ["\n--- RELEVANT GOLDEN SQL PATTERNS FOR REFERENCE ---"]
    for i, ex in enumerate(exemplars, 1):
        chunks.append(
            f"Pattern #{i}:\n"
            f"Target Question: {ex['question']}\n"
            f"Technique: {ex['technique']}\n"
            f"DuckDB SQL:\n{ex['sql']}\n"
        )
    chunks.append("--- END REFERENCE PATTERNS ---\n")
    return "\n".join(chunks)
