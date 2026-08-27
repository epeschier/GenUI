"""Query engine: question -> SQL (local LLM via tool calling) -> guardrail -> answer.

The LLM (Ollama) is given the real schema plus few-shot examples, and must emit a
``run_query(sql)`` tool call. The guardrail layer (``guard.py``) validates and
executes the SQL. Any error is fed back to the model, which corrects and retries
(a bounded, self-healing loop). The model then answers the user's question in
natural language using the returned rows.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ollama

import entities as entities_mod
import schema as schema_mod
from guard import (
    ValidationResult,
    apply_update,
    execute_readonly,
    format_result_for_llm,
    preview_update,
    validate_query,
    validate_update,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT / "data" / "northwind.db"
DEFAULT_MODEL = "qwen2.5:7b"

# Question -> SQL pairs that teach the model the schema idioms (JOINs, revenue,
# quoting the space-containing table name, date filtering, LIMIT).
FEW_SHOT_EXAMPLES: list[tuple[str, str]] = [
    (
        "Which customer has placed the most orders?",
        'SELECT c.CompanyName, COUNT(o.OrderID) AS OrderCount '
        'FROM Customers c JOIN Orders o ON c.CustomerID = o.CustomerID '
        'GROUP BY c.CompanyName ORDER BY OrderCount DESC LIMIT 5',
    ),
    (
        "What were total monthly sales in 2023?",
        "SELECT strftime('%Y-%m', o.OrderDate) AS Month, "
        "ROUND(SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)), 2) AS TotalSales "
        'FROM Orders o JOIN "Order Details" od ON o.OrderID = od.OrderID '
        "WHERE o.OrderDate >= '2023-01-01' AND o.OrderDate < '2024-01-01' "
        "GROUP BY Month ORDER BY Month",
    ),
    (
        "List the 10 most expensive products still in stock.",
        "SELECT ProductName, UnitPrice, UnitsInStock FROM Products "
        "WHERE UnitsInStock > 0 AND Discontinued = '0' "
        "ORDER BY UnitPrice DESC LIMIT 10",
    ),
    (
        "Which supplier provides the most products?",
        "SELECT s.CompanyName, COUNT(p.ProductID) AS ProductCount "
        "FROM Suppliers s JOIN Products p ON s.SupplierID = p.SupplierID "
        "GROUP BY s.CompanyName ORDER BY ProductCount DESC LIMIT 5",
    ),
    (
        "What are the top 5 products by revenue?",
        "SELECT p.ProductName, "
        "ROUND(SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)), 2) AS Revenue "
        'FROM Products p JOIN "Order Details" od ON p.ProductID = od.ProductID '
        "GROUP BY p.ProductName ORDER BY Revenue DESC LIMIT 5",
    ),
    (
        "How many orders were shipped to each country in 2023?",
        "SELECT ShipCountry, COUNT(*) AS OrderCount FROM Orders "
        "WHERE OrderDate >= '2023-01-01' AND OrderDate < '2024-01-01' "
        "GROUP BY ShipCountry ORDER BY OrderCount DESC",
    ),
    (
        "List orders shipped after November 2023 with customer, ship date and shipper.",
        "SELECT c.CompanyName AS CustomerName, o.ShippedDate AS ShipDate, "
        "s.CompanyName AS ShipperName FROM Orders o "
        "JOIN Customers c ON o.CustomerID = c.CustomerID "
        "JOIN Shippers s ON o.ShipVia = s.ShipperID "
        "WHERE o.ShippedDate >= '2023-12-01' ORDER BY o.ShippedDate LIMIT 20",
    ),
]

RUN_QUERY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_query",
        "description": (
            "Execute a READ-ONLY SQL SELECT query against the Northwind SQLite "
            "database and return the resulting rows. Use the exact table and "
            "column names from the schema. Quote identifiers containing spaces "
            'or special characters with double quotes, e.g. "Order Details". '
            "Always write a single SELECT (optionally with WITH). Prefer adding "
            "a LIMIT clause yourself. After receiving the result, answer the "
            "user's question in natural language based on the returned data."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "A single read-only SQL SELECT statement.",
                }
            },
            "required": ["sql"],
        },
    },
}

VISUALIZE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "visualize",
        "description": (
            "Tell the UI how to display the data returned by the most recent "
            "run_query call. Call this after run_query when the user asks for a "
            "chart (e.g. 'show a bar chart of ...') or when a chart clearly "
            "conveys the data better than a table (rankings, trends over time, "
            "proportions). x and y MUST be column names from the run_query "
            "result. y should be a numeric column; for rankings/trends use "
            "chart_type 'bar' or 'line', for parts-of-a-whole use 'pie', else "
            "'table'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "chart_type": {
                    "type": "string",
                    "enum": ["bar", "line", "pie", "table"],
                    "description": "Type of chart to display.",
                },
                "x": {
                    "type": "string",
                    "description": "Column for categories / x-axis labels.",
                },
                "y": {
                    "type": "string",
                    "description": "Numeric column for values / y-axis (not needed for table).",
                },
                "title": {
                    "type": "string",
                    "description": "Optional chart title.",
                },
            },
            "required": ["chart_type"],
        },
    },
}

CHART_TYPES = ("bar", "line", "pie", "table")

UPDATE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "apply_update",
        "description": (
            "Propose a change to EXISTING data via a single "
            "UPDATE ... SET ... WHERE ... statement. The change is NOT applied "
            "immediately: it is previewed (how many rows would change) and the "
            "user must confirm in the UI before it takes effect. Use exact "
            "table and column names from the schema; quote identifiers with "
            "spaces, e.g. \"Order Details\". ALWAYS include a WHERE clause that "
            "selects exactly the rows to change. Only UPDATE is allowed (never "
            "DELETE, INSERT, or DROP). After proposing, tell the user what will "
            "change and that they need to confirm."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "A single UPDATE statement with a WHERE clause.",
                }
            },
            "required": ["sql"],
        },
    },
}


class QueryCancelled(Exception):
    """Raised internally when the user cancels the in-flight query."""


def validate_chart_spec(
    spec: dict[str, Any], columns: list[str], rows: list[tuple]
) -> tuple[bool, str, dict[str, Any]]:
    """Validate a visualization spec against the actual result columns."""
    if not columns:
        return False, "Call run_query first to get data before visualizing.", {}

    chart_type = spec.get("chart_type")
    if chart_type not in CHART_TYPES:
        return (
            False,
            f"chart_type must be one of {', '.join(CHART_TYPES)}.",
            {},
        )
    if chart_type == "table":
        return True, "ok", {"chart_type": "table"}

    x, y = spec.get("x"), spec.get("y")
    if not x or not y:
        return False, f"'{chart_type}' chart requires both x and y columns.", {}
    if x not in columns:
        return False, f"x column '{x}' is not in the result columns: {columns}", {}
    if y not in columns:
        return False, f"y column '{y}' is not in the result columns: {columns}", {}

    # y should be numeric for a chart axis.
    if rows:
        sample = rows[0]
        idx = columns.index(y)
        if not isinstance(sample[idx], (int, float)):
            return (
                False,
                f"y column '{y}' must be numeric for a chart, but the values are "
                f"not (e.g. {sample[idx]!r}). Pick a numeric column or use "
                "chart_type 'table'.",
            )

    return (
        True,
        "ok",
        {
            "chart_type": chart_type,
            "x": x,
            "y": y,
            "title": (spec.get("title") or "").strip(),
        },
    )


def build_system_prompt(db_path: str | Path) -> str:
    """Compose the system prompt: role + schema + few-shot examples."""
    schema = schema_mod.load_schema(db_path)
    schema_text = schema_mod.schema_to_prompt_text(schema)

    entity_rules = entities_mod.entity_display_rules(
        entities_mod.load_entities()
    )
    entity_block = f"{entity_rules}\n\n" if entity_rules else ""

    examples = "\n\n".join(
        f"User: {q}\nSQL: {sql}" for q, sql in FEW_SHOT_EXAMPLES
    )

    return (
        "You are a helpful data analyst for the Northwind trading company. "
        "You answer questions about the database by first calling the run_query "
        "tool to fetch data, then replying in natural language with the answer.\n\n"
        "Rules:\n"
        "1. Always call run_query with a valid read-only SELECT before answering.\n"
        "2. Use EXACT table and column names. Never invent names.\n"
        "3. Keep each query simple and focused: a plain SELECT with JOIN, WHERE, "
        "GROUP BY, ORDER BY, LIMIT. Avoid nested/correlated subqueries; rewrite "
        "them as simple JOINs or as separate queries.\n"
        "4. If the question has multiple parts (e.g. 'total sales AND top "
        "categories'), call run_query once per part, each with a simple query.\n"
        "5. If a query fails, read the error, fix the SQL (check exact column "
        "names), and call run_query again.\n"
        "6. Be very concise in your final answer: 1-3 sentences that mention the "
        "key numbers. Do NOT repeat the whole dataset in text — the chart/table "
        "already displays it.\n"
        "7. Follow-up questions may refer to the previous result ('this list', "
        "'add column X', 'only show ones that...'). When the user asks to modify "
        "a previous result (add/remove columns, filter, sort, change the limit), "
        "ALWAYS call run_query again with an updated SELECT that actually applies "
        "the change. Do not merely describe the change in text.\n"
        "8. To display results: after run_query, if the user asked for a chart "
        "or a chart is clearly better than a table (rankings, trends, "
        "proportions), you MUST call the visualize tool with a spec (x = "
        "category column, y = numeric value column). Use 'bar' for rankings, "
        "'line' for trends over time, 'pie' for proportions. For a chart, the "
        "query should be aggregated (GROUP BY ... ORDER BY ... LIMIT) so there "
        "is one value per category. Otherwise use chart_type 'table'. "
        "NEVER put image links, markdown images (![...](url)) or URLs in your "
        "answer — the UI renders the chart from the visualize tool spec, and a "
        "broken image link looks like an error.\n"
        "9. Date handling: use ISO strings 'YYYY-MM-DD'. 'after <month> <year>' "
        "(e.g. 'after October 2023') means strictly after the END of that month: "
        "use >= '<year>-<next-month>-01' (e.g. ShippedDate >= '2023-11-01') or "
        "> '<year>-<month>-31'. When the question is about SHIPPED orders, "
        "filter on and display ShippedDate — never OrderDate.\n"
        "10. Result presentation is handled by the UI, not by your text. The UI "
        "automatically renders multiple returned rows as a table, and a single "
        "returned row as a field/value detail table (no header row). ALWAYS "
        "return the data through run_query so the UI can display it; NEVER put "
        "the data in your answer as a markdown table, bullet list, or inline "
        "list. Your answer must be only a short summary sentence (see rule 6).\n"
        "11. For a single-item detail question (e.g. 'details of product X', "
        "'information about customer Y'), return the ONE row with that item's "
        "fields via run_query — the UI shows it as a headerless field/value "
        "table. Your text answer is one brief sentence, never a bulleted list "
        "of the fields.\n"
        "12. When the user asks to CHANGE existing data (e.g. 'change the phone "
        "number of shipper X to Y'), call apply_update with a single "
        "UPDATE ... SET ... WHERE ... statement using exact schema names. "
        "ALWAYS include a precise WHERE clause that targets only the rows to "
        "change. The change is only PREVIEWED, not applied: after proposing, "
        "tell the user exactly what will change and that they must confirm in "
        "the UI. Never use DELETE, INSERT, or an UPDATE without WHERE.\n\n"
        f"{entity_block}"
        f"=== DATABASE SCHEMA ===\n{schema_text}\n\n"
        "=== REFERENCE EXAMPLES (question -> SQL) ===\n"
        f"{examples}"
    )


@dataclass
class QueryResult:
    question: str
    answer: str
    sql: str | None = None
    columns: list[str] | None = None
    rows: list[tuple] | None = None
    truncated: bool = False
    queries: list[dict[str, Any]] = field(default_factory=list)
    chart: dict[str, Any] | None = None
    cancelled: bool = False
    error: str | None = None
    attempts: int = 0
    model: str = DEFAULT_MODEL
    # Set when the model proposed a data change this turn (needs UI confirmation).
    pending_update: dict[str, Any] | None = None


class QueryEngine:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        db_path: str | Path = DEFAULT_DB_PATH,
        max_rows: int = 200,
        max_attempts: int = 4,
        temperature: float = 0.1,
        max_session_turns: int = 6,
    ) -> None:
        self.model = model
        self.db_path = str(Path(db_path))
        self.max_rows = max_rows
        self.max_attempts = max_attempts
        self.max_session_turns = max_session_turns
        self.options = {
            "temperature": temperature,
            "num_ctx": 8192,
        }
        self.system_prompt = build_system_prompt(self.db_path)
        self.entity_specs = entities_mod.load_entities()
        self._tool_results: list[dict[str, Any]] = []
        self._last_tool_result: dict[str, Any] = {}
        # Conversation transcript persisted across ask() calls so the model can
        # answer follow-ups like "now add the units in stock to that list".
        self._session_messages: list[dict[str, Any]] = []
        self._chart_spec: dict[str, Any] | None = None
        # A proposed (not yet applied) data change awaiting user confirmation.
        self._pending_update: dict[str, Any] | None = None
        # Cancellation + concurrency: cancel() aborts the in-flight generation
        # (closes the stream -> Ollama stops), the lock serializes ask() calls.
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    def reset_session(self) -> None:
        """Clear the conversational context (start a fresh session)."""
        self._session_messages = []
        self._tool_results = []
        self._last_tool_result = {}
        self._chart_spec = None
        self._pending_update = None

    def cancel(self) -> None:
        """Request cancellation of the in-flight query (safe from any thread)."""
        self._cancel.set()

    def reset_cancel(self) -> None:
        """Clear any pending cancellation (called at the start of each ask)."""
        self._cancel.clear()

    def apply_update_sql(self, sql: str) -> dict[str, Any]:
        """Apply a previously validated + previewed UPDATE (user confirmed it).

        Returns {ok, message, affected, sql}.
        """
        try:
            affected = apply_update(self.db_path, sql)
            return {
                "ok": True,
                "message": "ok",
                "affected": int(affected),
                "sql": sql,
            }
        except sqlite3.Error as exc:
            return {
                "ok": False,
                "message": f"Update failed: {exc}",
                "affected": 0,
                "sql": sql,
            }

    def cancel_pending_update(self) -> None:
        """Discard a proposed update that was not confirmed."""
        self._pending_update = None

    def run_readonly(self, sql: str) -> tuple[list[str], list[tuple], bool]:
        """Re-run a validated SELECT (used to refresh a panel after an update)."""
        return execute_readonly(self.db_path, sql, max_rows=self.max_rows)

    def _handle_tool_call(self, tool_call: Any) -> str:
        """Validate + run a tool call; returns the text to feed back to the LLM."""
        function = getattr(tool_call, "function", None)
        name = getattr(function, "name", None) or ""
        args = getattr(function, "arguments", None) or {}

        if name == "run_query":
            sql = str(args.get("sql", "")).strip()
            vr: ValidationResult = validate_query(sql, max_rows=self.max_rows)
            if not vr.ok:
                return f"ERROR: {vr.message}"
            try:
                cols, rows, truncated = execute_readonly(
                    self.db_path, vr.sql, max_rows=self.max_rows
                )
            except sqlite3.Error as exc:
                return (
                    f"ERROR: the query failed to run: {exc}. "
                    "Fix it: check that every table/column name is spelled "
                    "exactly as in the schema, and keep the query simple "
                    "(plain JOIN + GROUP BY, no nested subqueries). You may "
                    "call run_query more than once for different parts of the "
                    "question."
                )
            self._last_tool_result = {
                "sql": vr.sql,
                "columns": cols,
                "rows": rows,
                "truncated": truncated,
            }
            self._tool_results.append(dict(self._last_tool_result))
            return format_result_for_llm(cols, rows, truncated, self.max_rows)

        if name == "visualize":
            if not self._last_tool_result.get("columns"):
                return "ERROR: call run_query first to get data before visualizing."
            ok, msg, spec = validate_chart_spec(
                args,
                self._last_tool_result["columns"],
                self._last_tool_result.get("rows", []),
            )
            if not ok:
                return f"ERROR: {msg}"
            self._chart_spec = spec
            return f"OK: chart spec accepted: {json.dumps(spec)}"

        if name == "apply_update":
            sql = str(args.get("sql", "")).strip()
            vr: ValidationResult = validate_update(sql)
            if not vr.ok:
                return f"ERROR: {vr.message}"
            ok, reason = entities_mod.check_update_allowed(
                self.entity_specs, vr.sql
            )
            if not ok:
                return f"ERROR: {reason}"
            try:
                affected = preview_update(self.db_path, vr.sql)
            except sqlite3.Error as exc:
                return (
                    f"ERROR: the UPDATE failed: {exc}. Fix it: check that every "
                    "table/column name is spelled exactly as in the schema and "
                    "that the WHERE clause is correct, then call apply_update "
                    "again."
                )
            self._pending_update = {
                "sql": vr.sql,
                "affected": int(affected),
                "form": entities_mod.build_edit_form_data(
                    self.entity_specs, vr.sql, self.db_path, self.max_rows
                ),
            }
            return (
                f"PROPOSED UPDATE (NOT applied yet): {vr.sql} — this will change "
                f"{affected} row(s). Tell the user exactly what will change and "
                "that they must confirm in the UI before it is applied."
            )

        return f"ERROR: unknown tool '{name}'."

    @staticmethod
    def _tool_call_id(tool_call: Any) -> str | None:
        return getattr(tool_call, "id", None)

    @staticmethod
    def _trim_session(
        messages: list[dict[str, Any]], max_turns: int
    ) -> list[dict[str, Any]]:
        """Keep only the last ``max_turns`` user-question turns of a transcript."""
        if max_turns <= 0:
            return []
        user_indices = [
            i for i, m in enumerate(messages) if m.get("role") == "user"
        ]
        if len(user_indices) <= max_turns:
            return messages
        start = user_indices[-max_turns]
        return messages[start:]

    @staticmethod
    def _fallback_chart_spec(
        last_result: dict[str, Any], question: str
    ) -> dict[str, Any] | None:
        """Deterministic chart spec when the model forgot to call visualize.

        Only applies when the user explicitly asked for a chart/graph/plot, so it
        never surprises a plain table request. Picks x = first non-numeric column
        and y = first numeric column, with the chart type hinted by keywords.
        """
        columns = last_result.get("columns") or []
        rows = last_result.get("rows") or []
        if not columns or not rows:
            return None
        q = question.lower()
        if not any(k in q for k in ("chart", "graph", "plot", "visualize")):
            return None

        if any(k in q for k in ("pie", "proportion", "share")):
            ctype = "pie"
        elif any(k in q for k in ("line", "trend", "over time", "month")):
            ctype = "line"
        else:
            ctype = "bar"

        num_idx = next(
            (i for i, v in enumerate(rows[0]) if isinstance(v, (int, float))),
            None,
        )
        if num_idx is None:
            return None
        y = columns[num_idx]
        x = next((c for c in columns if c != y), None)
        if x is None:
            return None

        ok, _msg, spec = validate_chart_spec(
            {"chart_type": ctype, "x": x, "y": y}, columns, rows
        )
        return spec if ok else None

    def _chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> tuple[str, list[Any]]:
        """Stream one chat completion, aborting if cancelled.

        Returns (accumulated_content, tool_calls). Streaming lets us check the
        cancel flag between chunks; closing the stream (finally) closes the
        HTTP connection so Ollama stops generating server-side.
        """
        chunks = ollama.chat(
            model=self.model,
            messages=messages,
            tools=tools,
            options=self.options,
            stream=True,
        )
        content_parts: list[str] = []
        tool_calls: list[Any] = []
        try:
            for chunk in chunks:
                if self._cancel.is_set():
                    raise QueryCancelled()
                msg = chunk.message
                if msg.content:
                    content_parts.append(msg.content)
                if getattr(msg, "tool_calls", None):
                    tool_calls = msg.tool_calls
        finally:
            try:
                chunks.close()  # close the connection -> Ollama cancels generation
            except Exception:
                pass
        return "".join(content_parts), tool_calls

    def ask(self, question: str) -> QueryResult:
        """Run the full loop and return the answer (plus the data used).

        The previous turns in this session (questions, SQL, results) are kept in
        ``self._session_messages`` so the model can answer follow-ups.

        A lock serializes ask() calls so only one query runs per engine; call
        ``cancel()`` from another thread to abort the in-flight query.
        """
        with self._lock:
            return self._ask_locked(question)

    def _ask_locked(self, question: str) -> QueryResult:
        self.reset_cancel()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            *self._session_messages,
            {"role": "user", "content": question},
        ]
        self._tool_results = []
        self._last_tool_result = {}
        self._chart_spec = None
        self._pending_update = None
        retrieved = False
        proposed = False
        attempts = 0
        content = ""
        cancelled = False

        try:
            while attempts < self.max_attempts:
                attempts += 1
                msg_content, tool_calls = self._chat(
                    messages, [RUN_QUERY_TOOL, VISUALIZE_TOOL, UPDATE_TOOL]
                )

                if tool_calls:
                    retrieved = True
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg_content,
                            "tool_calls": [
                                tc.model_dump() for tc in tool_calls
                            ],
                        }
                    )
                    for tc in tool_calls:
                        tname = (
                            getattr(getattr(tc, "function", None), "name", "")
                            or ""
                        )
                        result_text = self._handle_tool_call(tc)
                        if (
                            tname == "apply_update"
                            and not result_text.startswith("ERROR")
                        ):
                            proposed = True
                        tool_msg: dict[str, Any] = {
                            "role": "tool",
                            "content": result_text,
                        }
                        tc_id = self._tool_call_id(tc)
                        if tc_id:
                            tool_msg["tool_call_id"] = tc_id
                        messages.append(tool_msg)
                    continue  # model should now produce a final answer

                # No tool call this message.
                content = msg_content.strip()
                if content and (retrieved or proposed):
                    break
                if not (retrieved or proposed):
                    # The model answered (or said nothing) WITHOUT querying the
                    # database for the current question. Accepting this risks
                    # echoing stale data from an earlier turn into the current
                    # panel, so nudge it to fetch fresh data for THIS question.
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "You answered without fetching any data for the "
                                "current question. Call the run_query tool with "
                                "an appropriate fresh SELECT for THIS question, "
                                "then answer based on the returned rows."
                            ),
                        }
                    )
            else:
                content = ""
        except QueryCancelled:
            cancelled = True

        # Persist this turn (everything after the system message) as session
        # context — unless the query was cancelled mid-flight.
        if not cancelled:
            self._session_messages = self._trim_session(
                messages[1:], self.max_session_turns
            )

        # If the user asked for a chart but the model never called visualize,
        # fall back to a deterministic chart spec built from the result.
        if not cancelled and content and self._chart_spec is None:
            self._chart_spec = self._fallback_chart_spec(
                self._last_tool_result, question
            )

        if cancelled:
            return QueryResult(
                question=question,
                answer="",
                cancelled=True,
                error="Query cancelled by the user.",
                queries=self._tool_results,
                chart=self._chart_spec,
                model=self.model,
                attempts=attempts,
                **self._last_tool_result,
            )
        if content:
            return QueryResult(
                question=question,
                answer=content,
                queries=self._tool_results,
                chart=self._chart_spec,
                model=self.model,
                attempts=attempts,
                pending_update=(
                    self._pending_update if (proposed and not cancelled) else None
                ),
                **self._last_tool_result,
            )
        return QueryResult(
            question=question,
            answer="",
            error=(
                "Could not produce a valid answer after "
                f"{self.max_attempts} attempts."
            ),
            queries=self._tool_results,
            chart=self._chart_spec,
            model=self.model,
            attempts=attempts,
            pending_update=(
                self._pending_update if (proposed and not cancelled) else None
            ),
            **self._last_tool_result,
        )


def ping_ollama() -> bool:
    """Check the local Ollama server is reachable."""
    try:
        ollama.list()
        return True
    except Exception:
        return False


def list_models() -> list[str]:
    try:
        return [m.model for m in (ollama.list().models or [])]
    except Exception:
        return []


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "Which customer has placed the most orders?"
    engine = QueryEngine()
    result = engine.ask(q)
    print(f"\nQUESTION: {result.question}\n")
    print(f"ANSWER: {result.answer}\n")
    if result.sql:
        print(f"SQL:\n{result.sql}\n")
    if result.columns:
        print(f"COLUMNS: {result.columns}")
        print(f"ROWS ({len(result.rows or [])}):")
        for r in (result.rows or [])[:10]:
            print("  ", r)
    if result.error:
        print(f"ERROR: {result.error}")
    print(f"(attempts: {result.attempts}, model: {result.model})")
