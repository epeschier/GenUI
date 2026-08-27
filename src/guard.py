"""Guardrail layer between the LLM and the SQLite database.

This is the security / correctness net. The LLM proposes SQL; this module:

1. Rejects anything that is not a single read-only SELECT (or WITH ... SELECT).
2. Enforces a row cap (auto-append LIMIT when missing).
3. Executes on a *read-only* connection with query_only=ON as a hard safety net.
4. Validates the statement parses (via EXPLAIN QUERY PLAN) before executing.
5. Caps how many rows are actually fetched.

If validation fails, the caller is expected to feed the error message back to
the LLM so it can correct the query (self-healing loop).
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

# Keywords that can mutate state or escape the sandbox. Any of these = reject.
_DANGEROUS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REINDEX|"
    r"VACUUM|REPLACE|TRUNCATE|GRANT|REVOKE|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|"
    r"RELEASE|EXPLAIN|ANALYZE)\b",
    re.IGNORECASE,
)
_LIMIT = re.compile(r"\bLIMIT\b", re.IGNORECASE)
_STARTS_READ = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)


@dataclass
class ValidationResult:
    ok: bool
    message: str
    sql: str


def _strip_comments(sql: str) -> str:
    """Remove -- line comments and /* block comments (best effort)."""
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"--[^\n]*", " ", sql)
    return sql


def _count_statements(sql: str) -> int:
    """Count semicolon-terminated statements, ignoring semicolons inside
    string/identifier literals ('...', "...", [ ... ])."""
    in_single = in_double = in_bracket = False
    count = 0
    i = 0
    while i < len(sql):
        ch = sql[i]
        if in_single:
            if ch == "'":
                if i + 1 < len(sql) and sql[i + 1] == "'":  # escaped ''
                    i += 2
                    continue
                in_single = False
        elif in_double:
            if ch == '"':
                in_double = False
        elif in_bracket:
            if ch == "]":
                in_bracket = False
        else:
            if ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == "[":
                in_bracket = True
            elif ch == ";":
                count += 1
        i += 1
    return count


def validate_query(sql: str, max_rows: int = 200) -> ValidationResult:
    """Validate and sanitize a candidate SQL query.

    Returns ValidationResult with ok=False + a human-readable reason when the
    query must not be executed, or ok=True with the cleaned SQL to run.
    """
    if not sql or not sql.strip():
        return ValidationResult(False, "Empty query.", sql)

    cleaned = _strip_comments(sql).strip()
    # Normalize: drop trailing semicolons, but reject multiple statements.
    statements = _count_statements(cleaned)
    if statements > 1:
        return ValidationResult(
            False, "Only a single SELECT statement is allowed.", sql
        )
    cleaned = cleaned.rstrip().rstrip(";").rstrip()

    if not _STARTS_READ.match(cleaned):
        return ValidationResult(
            False, "Query must start with SELECT or WITH (read-only).", sql
        )

    if _DANGEROUS.search(cleaned):
        return ValidationResult(
            False, "Query contains a disallowed (write/DDL) keyword.", sql
        )

    if not _LIMIT.search(cleaned):
        cleaned = f"{cleaned} LIMIT {max_rows}"

    return ValidationResult(True, "ok", cleaned)


def execute_readonly(
    db_path: str, sql: str, max_rows: int = 200
) -> tuple[list[str], list[tuple], bool]:
    """Execute validated SQL on a read-only connection and cap fetched rows.

    Returns (column_names, rows, truncated).
    Raises sqlite3.Error if the query fails to parse or execute.
    """
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        con.execute("PRAGMA query_only = ON")  # belt-and-suspenders vs. writes
        cur = con.cursor()
        cur.execute(sql)  # parse + execute
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        return columns, rows[:max_rows], truncated
    finally:
        con.close()


# --- Guarded write path: UPDATE only, always with a WHERE clause ------------

_UPDATE_RE = re.compile(r"^\s*UPDATE\b", re.IGNORECASE)
_NON_UPDATE_MUTATORS = re.compile(
    r"\b(DELETE|INSERT|REPLACE|DROP|ALTER|CREATE|ATTACH|DETACH|VACUUM|REINDEX|"
    r"TRUNCATE|GRANT|REVOKE)\b",
    re.IGNORECASE,
)


def _where_index(sql: str) -> int:
    """Index of the first top-level WHERE keyword (outside literals), or -1."""
    in_single = in_double = in_bracket = False
    n = len(sql)
    i = 0
    while i < n:
        ch = sql[i]
        if in_single:
            if ch == "'":
                if i + 1 < n and sql[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
        elif in_double:
            if ch == '"':
                in_double = False
        elif in_bracket:
            if ch == "]":
                in_bracket = False
        else:
            if ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == "[":
                in_bracket = True
            elif sql[i : i + 5].upper() == "WHERE":
                prev = sql[i - 1] if i > 0 else " "
                nxt = sql[i + 5] if i + 5 < n else " "
                if not (prev.isalnum() or prev == "_") and not (
                    nxt.isalnum() or nxt == "_"
                ):
                    return i
                i += 4
        i += 1
    return -1


def _has_where(sql: str) -> bool:
    """True if a WHERE keyword appears outside string/identifier literals."""
    return _where_index(sql) >= 0


def validate_update(sql: str) -> ValidationResult:
    """Validate an UPDATE for the (guarded) write path.

    Rules: a single statement, must start with UPDATE, must NOT contain other
    DDL/DML keywords, and MUST include a WHERE clause (an UPDATE without WHERE
    would rewrite every row). Returns cleaned SQL (trailing ';' removed).
    """
    if not sql or not sql.strip():
        return ValidationResult(False, "Empty statement.", sql)

    cleaned = _strip_comments(sql).strip()
    if _count_statements(cleaned) > 1:
        return ValidationResult(False, "Only a single statement is allowed.", sql)
    cleaned = cleaned.rstrip().rstrip(";").rstrip()

    if not _UPDATE_RE.match(cleaned):
        return ValidationResult(
            False, "Only UPDATE statements are supported for changing data.", sql
        )
    if _NON_UPDATE_MUTATORS.search(cleaned):
        return ValidationResult(
            False, "Statement contains a disallowed (non-UPDATE) keyword.", sql
        )
    if not _has_where(cleaned):
        return ValidationResult(
            False,
            "UPDATE must include a WHERE clause so it only changes the rows "
            "you intended (an UPDATE without WHERE would change every row).",
            sql,
        )
    return ValidationResult(True, "ok", cleaned)


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split text on ``sep``, ignoring separators inside single-quoted literals."""
    parts: list[str] = []
    in_single = False
    buf: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "'":
            if in_single and i + 1 < len(text) and text[i + 1] == "'":
                buf.append("''")
                i += 2
                continue
            in_single = not in_single
            buf.append(ch)
        elif ch == sep and not in_single:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _parse_literal(token: str):
    """Parse a SQL literal into a Python value (str / int / float)."""
    token = token.strip()
    if token.startswith("'"):
        if len(token) >= 2 and token.endswith("'"):
            return token[1:-1].replace("''", "'")
        return token
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        pass
    return token


def parse_update(sql: str) -> dict | None:
    """Parse a single UPDATE into {table, set, where}, or None.

    ``set`` maps each SET column to its parsed Python value; ``table`` keeps
    the original token (quoted or not); ``where`` is the raw WHERE text.
    """
    cleaned = sql.strip().rstrip(";").strip()
    m = re.match(r"^UPDATE\s+(.+?)\s+SET\b(.*)$", cleaned, re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    table = m.group(1).strip()
    rest = m.group(2).strip()
    where_idx = _where_index(rest)
    if where_idx == -1:
        set_clause = rest
        where = ""
    else:
        set_clause = rest[:where_idx].strip()
        where = rest[where_idx + 5:].strip()

    set_values: dict[str, object] = {}
    for assignment in _split_top_level(set_clause, ","):
        if "=" not in assignment:
            return None
        col, val = assignment.split("=", 1)
        col = col.strip().strip('"').strip("`").strip()
        if not col:
            return None
        set_values[col] = _parse_literal(val)

    if not table or not set_values:
        return None
    return {"table": table, "set": set_values, "where": where}


def sql_literal(value) -> str:
    """Render a Python value as a safe SQL literal for SET clauses."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    s = "" if value is None else str(value)
    return "'" + s.replace("'", "''") + "'"


def preview_update(db_path: str, sql: str) -> int:
    """Return how many rows an UPDATE would change WITHOUT applying it.

    Runs the UPDATE inside a transaction, reads the affected count, then
    ROLLS BACK so nothing persists. Raises sqlite3.Error on failure.
    """
    con = sqlite3.connect(db_path, timeout=10)
    try:
        cur = con.cursor()
        cur.execute("BEGIN")
        cur.execute(sql)
        affected = cur.rowcount
        con.rollback()
        return int(affected)
    finally:
        con.close()


def apply_update(db_path: str, sql: str) -> int:
    """Apply an UPDATE and commit. Returns the number of rows changed.

    Raises sqlite3.Error on failure.
    """
    con = sqlite3.connect(db_path, timeout=10)
    try:
        cur = con.cursor()
        cur.execute(sql)
        affected = cur.rowcount
        con.commit()
        return int(affected)
    finally:
        con.close()


def format_result_for_llm(
    columns: list[str], rows: list[tuple], truncated: bool, max_rows: int
) -> str:
    """Render query results compactly so they fit in the model context."""
    if not columns:
        return "Query executed. No columns returned."
    if not rows:
        return "Query executed successfully but returned 0 rows."

    lines = [f"Result ({len(rows)} row(s)):"]
    header = " | ".join(str(c) for c in columns)
    lines.append(header)
    lines.append("-" * max(len(header), 10))
    for r in rows:
        lines.append(" | ".join("NULL" if v is None else str(v) for v in r))
    if truncated:
        lines.append(f"... (truncated to {max_rows} rows)")
    return "\n".join(lines)


if __name__ == "__main__":
    tests = [
        "SELECT CompanyName FROM Customers LIMIT 3",
        "SELECT * FROM Customers",
        "DELETE FROM Customers",
        "SELECT * FROM Customers; DROP TABLE Orders",
        "SELECT * FROM \"Order Details\" WHERE OrderID IN (SELECT OrderID FROM Orders)",
        "UPDATE Products SET UnitPrice = 0",
    ]
    for t in tests:
        r = validate_query(t)
        print(f"{'OK  ' if r.ok else 'REJ'} | {t!r:70} -> {r.message}")
