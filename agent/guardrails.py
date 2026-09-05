"""AST-level SQL Guardrails for Home Credit Agent.

Implements strict whitelist security checking using sqlglot to guarantee:
1. Only single-statement queries are executed (prevention of semicolon batching).
2. Only SELECT / UNION analytical statements are allowed (prohibition of DDL/DML/System commands).
3. Only authorized warehouse tables (or explicit CTEs) can be referenced.
4. DuckDB external filesystem access functions (read_csv, read_parquet, etc.) are blocked.
"""

from typing import Tuple, Optional, Set
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


class SQLSecurityError(ValueError):
    """Raised when generated SQL violates AST guardrail security policies."""
    pass


ALLOWED_TABLES: Set[str] = {
    "application_train",
    "bureau",
    "previous_application",
}

DISALLOWED_ROOT_TYPES = (
    exp.Drop,
    exp.Attach,
    exp.Detach,
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Create,
    exp.Alter,
    exp.Pragma,
    exp.Copy,
    exp.Command,
    exp.Commit,
    exp.Rollback,
    exp.TruncateTable,
    exp.Merge,
)

DISALLOWED_FUNCTIONS: Set[str] = {
    "read_csv",
    "read_csv_auto",
    "read_parquet",
    "read_json",
    "read_json_auto",
    "scan_csv",
    "scan_parquet",
    "system",
    "query",
    "glob",
    "exec",
    "eval",
    "shell",
    "load_extension",
    "install_extension",
}


def validate_sql_ast(sql: str) -> None:
    """Validates SQL string against strict analytical guardrail rules using sqlglot.

    Raises:
        SQLSecurityError: If query violates security rules or contains disallowed operations.
    """
    if not sql or not sql.strip():
        raise SQLSecurityError("SQL query is empty.")

    clean_sql = sql.strip().rstrip(";")

    try:
        expressions = sqlglot.parse(clean_sql, read="duckdb")
    except ParseError as e:
        raise SQLSecurityError(f"SQL Syntax Error during AST parsing: {e}") from e

    if not expressions:
        raise SQLSecurityError("No valid SQL expressions parsed.")

    if len(expressions) > 1:
        raise SQLSecurityError(
            f"Multiple SQL statements detected ({len(expressions)}). Only single SELECT queries are permitted."
        )

    root_expr = expressions[0]

    # 1. Statement Type Verification
    if not isinstance(root_expr, (exp.Select, exp.Union)):
        raise SQLSecurityError(
            f"Disallowed SQL statement type: {type(root_expr).__name__}. Only SELECT queries are permitted."
        )

    # 2. Check AST for any disallowed DDL/DML/System operations
    for node in root_expr.walk():
        if isinstance(node, DISALLOWED_ROOT_TYPES):
            raise SQLSecurityError(
                f"Disallowed DDL/DML/System operation in AST: {type(node).__name__}"
            )

        # 3. Check for disallowed external filesystem or system functions
        cname = type(node).__name__.lower().replace("_", "")
        sname = (getattr(node, "sql_name", lambda: "")() or "").lower().replace("_", "")
        aname = (getattr(node, "name", "") or getattr(node, "key", "") or "").lower().replace("_", "")
        identified_names = {cname, sname, aname}
        for dis in DISALLOWED_FUNCTIONS:
            dis_clean = dis.replace("_", "")
            if any(dis_clean in name for name in identified_names if name):
                raise SQLSecurityError(
                    f"Disallowed DuckDB function call detected: '{dis}()'. External filesystem/system functions are blocked."
                )

    # 4. Check Tables against Whitelist (including CTE aliases)
    ctes: Set[str] = set()
    for cte in root_expr.find_all(exp.CTE):
        if hasattr(cte, "alias_or_name") and cte.alias_or_name:
            ctes.add(cte.alias_or_name.lower())
        elif cte.alias:
            ctes.add(str(cte.alias).lower())

    for table_node in root_expr.find_all(exp.Table):
        table_name = table_node.name.lower()
        if table_name not in ALLOWED_TABLES and table_name not in ctes:
            raise SQLSecurityError(
                f"Disallowed table reference: '{table_node.name}'. Only {sorted(ALLOWED_TABLES)} or defined CTEs are permitted."
            )


def is_safe_sql(sql: str) -> Tuple[bool, Optional[str]]:
    """Convenience helper to check SQL safety without throwing an exception.

    Returns:
        (True, None) if safe.
        (False, error_message) if unsafe.
    """
    try:
        validate_sql_ast(sql)
        return True, None
    except SQLSecurityError as exc:
        return False, str(exc)
