"""Streamlit UI for the Northwind + local LLM POC.

Renders a live "page" (answer + chart + data) that updates in place as the user
asks questions. Input is pinned to the bottom; no chat history is shown.

Run with:  streamlit run src/app.py
"""
from __future__ import annotations

import html
import re
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")


def _sanitize_answer(text: str) -> str:
    """Strip markdown image links the model sometimes hallucinates."""
    return _MD_IMAGE_RE.sub("", text)


def _strip_markdown_tables(text: str) -> str:
    """Remove markdown table blocks so the data table below is the only table."""
    return "\n".join(
        line for line in text.split("\n") if not line.strip().startswith("|")
    )


_TITLE_PREFIXES = (
    "add a panel showing ", "add a panel with ", "add a panel for ",
    "add another panel showing ", "add another panel with ",
    "create a panel showing ", "create a panel with ",
    "new panel showing ", "new panel with ",
    "give me a list of all ", "give me a list of the ", "give me a list of ",
    "show me a list of all ", "show me a list of ", "show a list of ",
    "list all the ", "list all ", "list the ", "list of all ", "list of ",
    "show me a bar chart of ", "show me a line chart of ", "show me a pie chart of ",
    "show a bar chart of ", "show a line chart of ", "show a pie chart of ",
    "draw a bar chart of ", "draw a line chart of ", "draw a pie chart of ",
    "bar chart of ", "line chart of ", "pie chart of ",
    "show me all ", "show me the ", "show me ", "show all ",
    "generate a list of ", "create a list of ", "make a list of ",
    "can you give me ", "can you show me ", "can you tell me ",
    "which ", "what are the ", "what is the ", "what are ", "what is ",
    "give me the ", "give me ", "tell me the ", "tell me ", "i want to see ",
)


def _make_title(question: str) -> str:
    """Turn the user's question into a short descriptive title."""
    q = question.strip().strip("?.").strip()
    low = q.lower()
    for p in _TITLE_PREFIXES:
        if low.startswith(p):
            q = q[len(p):].strip()
            low = q.lower()
            break
    for art in ("a ", "an ", "the "):
        if low.startswith(art):
            q = q[len(art):].strip()
            break
    return q[:1].upper() + q[1:] if q else "Results"


_FOLLOWUP_STARTERS = (
    "add", "and", "also", "then", "now", "but", "only", "just",
    "sort", "sort by", "filter", "remove", "exclude", "include",
    "change", "update", "instead", "with", "without", "limit",
    "show only", "only show", "give me the top", "show me the top",
    "what about", "how about",
)


def _is_followup(question: str) -> bool:
    """Heuristic: is this a modifier of the current page rather than a new topic?"""
    q = question.strip().lower()
    if len(q) < 25:
        return True
    return q.startswith(_FOLLOWUP_STARTERS)


_ADD_PANEL_MARKERS = (
    "add a panel", "add panel", "add a new panel", "add another panel",
    "create a panel", "create another panel", "create a new panel",
    "new panel", "another panel", "extra panel", "second panel",
    "additional panel", "separate panel",
)


def _is_add_panel(question: str) -> bool:
    """True when the user asks to add a NEW panel next to the existing ones."""
    q = question.lower()
    return any(m in q for m in _ADD_PANEL_MARKERS)


def _empty_panel() -> dict:
    """A placeholder panel created by the Add panel button; the next question
    typed by the user fills it."""
    return {
        "empty": True,
        "question": "New panel",
        "base_question": "New panel",
        "answer": "",
        "queries": [],
        "chart": None,
        "columns": None,
        "rows": [],
    }

sys.path.insert(0, str(Path(__file__).resolve().parent))

from query_engine import (  # noqa: E402
    DEFAULT_DB_PATH,
    DEFAULT_MODEL,
    QueryEngine,
    list_models,
    ping_ollama,
)

import entities as entities_mod  # noqa: E402
from guard import sql_literal  # noqa: E402

# Per-entity presentation contract (entities/*.md). Loaded once at startup.
ENTITY_SPECS = entities_mod.load_entities()

st.set_page_config(
    page_title="GenUI · Northwind",
    page_icon="🗄️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def load_css() -> None:
    """Inject custom CSS (assets/style.css) into the app."""
    try:
        css = (ASSETS / "style.css").read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except OSError:
        pass


load_css()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🗄️ GenUI Northwind")
    st.caption("Local LLM → SQL → guardrail → answer")

    if not ping_ollama():
        st.error(
            "Ollama server not reachable. Make sure the Ollama app is running "
            "and a model is pulled (`ollama pull qwen2.5:7b`)."
        )
        st.stop()

    models = list_models() or [DEFAULT_MODEL]
    selected_model = st.selectbox("Model", models, index=models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0)
    db_path = st.text_input("Database path", value=str(DEFAULT_DB_PATH))
    max_rows = st.slider("Max result rows", 20, 500, 200, 20)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)

    # Off by default: only render the per-panel SQL debug expanders when enabled.
    st.toggle(
        "Show SQL debug",
        value=False,
        key="show_sql_debug",
        help="Show the SQL queries that were executed for each panel.",
    )

    st.divider()
    st.caption(
        "The LLM writes SQL via a tool call. A guardrail layer "
        "validates it (read-only, SELECT-only, row-capped) before it "
        "touches the database."
    )


@st.cache_resource(show_spinner=False)
def get_engine(model: str, path: str, rows: int, temp: float) -> QueryEngine:
    return QueryEngine(
        model=model, db_path=path, max_rows=rows, temperature=temp
    )


@st.cache_resource(show_spinner=False)
def _table_fk_columns(db_path: str, table: str) -> frozenset[str]:
    """Foreign-key column names for a table (used to hide keys in edit forms)."""
    import schema as schema_mod
    try:
        schema = schema_mod.load_schema(db_path)
    except Exception:
        return frozenset()
    ti = schema.tables.get(table)
    return frozenset(fk.from_col for fk in (ti.foreign_keys if ti else []))


engine = get_engine(selected_model, db_path, max_rows, temperature)

with st.sidebar:
    if st.button("🗑️ Reset page", help="Clear all panels and reset context"):
        engine.reset_session()
        st.session_state.panels = []
        st.session_state["edit_target"] = None
        st.session_state["chat_messages"] = []
        st.rerun()


def render_chart(
    chart: dict | None,
    rows: list[tuple] | None,
    columns: list[str] | None,
) -> None:
    """Render a plotly chart from a validated chart spec + the result data."""
    if not chart or not rows or not columns:
        return
    if chart.get("chart_type") == "table":
        return
    x, y = chart.get("x"), chart.get("y")
    if not x or not y or x not in columns or y not in columns:
        st.warning("Chart spec references unknown columns; showing table instead.")
        return
    try:
        df = pd.DataFrame(rows, columns=columns)
        ctype = chart["chart_type"]
        title = chart.get("title") or ""
        if ctype == "bar":
            fig = px.bar(df, x=x, y=y, title=title)
        elif ctype == "line":
            fig = px.line(df, x=x, y=y, title=title, markers=True)
        elif ctype == "pie":
            fig = px.pie(df, names=x, values=y, title=title)
        else:
            return
        fig.update_layout(
            height=440,
            margin=dict(t=50, b=10, l=10, r=10),
            template="plotly_white",
        )
        st.plotly_chart(fig, width="stretch")
    except Exception as exc:  # never crash the chat on a bad chart
        st.warning(f"Could not render chart ({exc}); showing table instead.")


def render_sql_debug(queries: list[dict]) -> None:
    """Collapsed expander showing the SQL that was executed (debug only)."""
    if not queries:
        return
    with st.expander("🔍 View SQL (debug)", expanded=False):
        for i, q in enumerate(queries, 1):
            st.markdown(f"**Query {i}**")
            st.code(q["sql"], language="sql")


def _render_detail_table(columns: list[str], row: tuple) -> None:
    """Render a single-row result (e.g. details of one item) as a table with
    the field name on the left and the value on the right, and NO header row."""
    rows_html = "".join(
        f"<tr><td class='genui-field'>{html.escape(str(col))}</td>"
        f"<td class='genui-value'>{html.escape('' if val is None else str(val))}</td></tr>"
        for col, val in zip(columns, row)
    )
    st.markdown(
        f"<div class='genui-detail-table'><table>{rows_html}</table></div>",
        unsafe_allow_html=True,
    )


def _last_sql(queries: list | None) -> str | None:
    """The SQL of the last executed tool query (used for entity detection)."""
    if not queries:
        return None
    last = queries[-1]
    if isinstance(last, dict):
        return last.get("sql")
    return None


# ---------------------------------------------------------------- query runner
def _run_prompt(question: str):
    """Run a question in a worker thread, keeping the main thread responsive so
    the built-in Stop button can interrupt. Returns a QueryResult (raises on stop)."""
    prev = st.session_state.get("query_thread")
    if prev and prev.is_alive():
        engine.cancel()
        prev.join(timeout=10)

    holder: dict = {}

    def _work() -> None:
        holder["result"] = engine.ask(question)

    thread = threading.Thread(target=_work, daemon=True, name="genui-query")
    thread.start()
    st.session_state["query_thread"] = thread

    status = st.empty()
    t0 = time.monotonic()
    try:
        with st.spinner(f"Asking {engine.model}…"):
            ticks = 0
            while thread.is_alive():
                ticks += 1
                time.sleep(0.25)
                if ticks % 4 == 0:  # ~1s: st.* call = yield point for Stop
                    status.caption(
                        f"Still working… {int(time.monotonic() - t0)}s"
                    )
            status.empty()
        return holder["result"]
    except BaseException:
        # Stop button (or Ctrl+C): abort (closes the stream -> Ollama stops).
        engine.cancel()
        thread.join(timeout=10)
        raise


# ---------------------------------------------------------------- page state
if "panels" not in st.session_state:
    st.session_state.panels = []


def _confirm_question(question: str) -> str:
    """Turn the user's update request into a plain-language confirmation."""
    q = question.strip().strip("?.").strip()
    low = q.lower()
    for prefix in (
        "please ",
        "can you ",
        "could you ",
        "i want to ",
        "i'd like to ",
        "would you ",
    ):
        if low.startswith(prefix):
            q = q[len(prefix):].strip()
            break
    return f"Are you sure you want to {q}?"


def _build_update_sql(form: dict, new_values: dict) -> str:
    """Reassemble the UPDATE from the edit form inputs, keeping the model's WHERE."""
    sets = [f"{f.col} = {sql_literal(new_values[f.col])}" for f in form["editable"]]
    return f"UPDATE {form['table']} SET {', '.join(sets)} WHERE {form['where']}"


def _apply_and_toast(sql: str, refresh_panel: int | None = None) -> None:
    """Apply an UPDATE, queue the outcome toast, and optionally mark a panel
    for a data refresh after the write."""
    outcome = engine.apply_update_sql(sql)
    if outcome["ok"]:
        st.session_state["toast_msg"] = (
            f"Updated {outcome['affected']} row(s).",
            "✅",
        )
        if refresh_panel is not None:
            st.session_state["refresh_panel"] = refresh_panel
    else:
        st.session_state["toast_msg"] = (outcome["message"], "⚠️")


@st.dialog("Confirm data change")
def confirm_update_dialog(question: str, sql: str, affected: int | None) -> None:
    """Modal popup: plain-language question + Apply / Cancel (no raw SQL)."""
    st.write(question)
    if affected is not None:
        st.caption(f"This change affects {affected} row(s).")
    c1, c2 = st.columns(2)
    with c1:
        if st.button(
            "✅ Apply",
            type="primary",
            help="Apply this change to the database",
        ):
            _apply_and_toast(sql)
            st.rerun()
    with c2:
        if st.button("✖ Cancel", help="Discard this proposed change"):
            st.rerun()


@st.dialog("Edit data")
def edit_form_dialog(form: dict) -> None:
    """Generated edit form: read-only fields as static text, editable fields
    as inputs pre-filled with the proposed values (from the entity spec)."""
    st.write(f"Edit **{form.get('entity') or form['table']}**")

    readonly = form.get("readonly") or []
    current = form.get("current") or {}
    if readonly:
        for col in readonly:
            if col in current:
                st.markdown(f"**{col}:** {current[col]}")
        st.divider()

    editable = form.get("editable") or []
    proposed = form.get("proposed") or {}
    new_values: dict = {}
    for f in editable:
        val = proposed.get(f.col, current.get(f.col))
        label = f.label or f.col
        if f.type == "integer":
            init = int(val) if isinstance(val, (int, float)) else 0
            new_values[f.col] = st.number_input(
                label,
                value=init,
                min_value=int(f.min) if f.min is not None else None,
                max_value=int(f.max) if f.max is not None else None,
                step=1,
            )
        elif f.type == "number":
            init = float(val) if isinstance(val, (int, float)) else 0.0
            new_values[f.col] = st.number_input(
                label,
                value=init,
                min_value=float(f.min) if f.min is not None else None,
                max_value=float(f.max) if f.max is not None else None,
            )
        else:
            new_values[f.col] = st.text_input(
                label, value="" if val is None else str(val)
            )

    st.caption("Only the editable fields can be changed.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("💾 Save", type="primary"):
            _apply_and_toast(
                _build_update_sql(form, new_values),
                refresh_panel=form.get("refresh_panel"),
            )
            st.rerun()
    with c2:
        if st.button("✖ Cancel"):
            st.rerun()


def _maybe_open_confirm_dialog() -> None:
    """Open the confirmation popup (or the generated edit form) once per proposal."""
    pending = st.session_state.get("confirm_pending")
    if not pending:
        return
    st.session_state["confirm_pending"] = None
    if pending.get("form"):
        edit_form_dialog(pending["form"])
    else:
        confirm_update_dialog(
            pending["question"], pending["sql"], pending.get("affected")
        )


def _show_pending_toast() -> None:
    """Show a one-shot toast (e.g. after a data update is applied)."""
    msg = st.session_state.pop("toast_msg", None)
    if msg:
        st.toast(msg[0], icon=msg[1])


def _sort_value(v):
    """Sort key that keeps None values first and avoids mixed-type errors."""
    return "" if v is None else v


def _sort_rows(rows: list[tuple], col_index: int, reverse: bool) -> None:
    """Sort rows in place by a column index (safe for None / mixed types)."""
    try:
        rows.sort(key=lambda r: _sort_value(r[col_index]), reverse=reverse)
    except TypeError:
        rows.sort(
            key=lambda r: str(_sort_value(r[col_index])), reverse=reverse
        )


def _render_list_table(
    spec, raw_columns: list[str], cols: list[str], labels: list[str],
    rows: list[tuple], panel_idx: int,
) -> None:
    """Render a multi-row list as ONE uniform table component.

    Every list result uses this same grid (header row + bordered rows), so
    editable and non-editable entities render identically. The header cells are
    sortable: click toggles ascending/descending (state persisted on the
    panel). Editable entities get a trailing 'Edit' link-style button column;
    the hidden identity column targets the row but is not shown.
    """
    id_col = spec.id if (spec and spec.list_editable) else None
    visible = [(c, l) for c, l in zip(cols, labels) if c != id_col]
    has_edit = bool(
        id_col and spec and spec.edit_editable and id_col in raw_columns
    )
    n = len(visible)
    ratios = [1.0] * n + ([0.5] if has_edit else [])
    fk_cols = (
        _table_fk_columns(db_path, spec.table) if has_edit else frozenset()
    )

    panel = st.session_state.panels[panel_idx]
    sort_col = panel.get("sort_col")
    sort_dir = panel.get("sort_dir", 1)

    with st.container(key=f"genui-table-{panel_idx}"):
        # Header row: sortable buttons styled as the table header via CSS.
        header = st.columns(ratios)
        for j, (c, lab) in enumerate(visible):
            arrow = (
                " ▲" if c == sort_col and sort_dir == 1 else
                " ▼" if c == sort_col else ""
            )
            with header[j]:
                if st.button(
                    f"{lab}{arrow}",
                    key=f"sort-{panel_idx}-{c}",
                    help=f"Sort by {lab}",
                ):
                    if panel.get("sort_col") == c:
                        panel["sort_dir"] = -int(panel.get("sort_dir", 1))
                    else:
                        panel["sort_col"] = c
                        panel["sort_dir"] = 1
                    pr = panel.get("rows")
                    if isinstance(pr, list) and c in raw_columns:
                        _sort_rows(
                            pr, raw_columns.index(c), panel["sort_dir"] == -1
                        )
                    st.rerun(scope="fragment")
        if has_edit:
            header[n].markdown("")

        for r_idx, row in enumerate(rows):
            cells = st.columns(ratios)
            for j, (c, _) in enumerate(visible):
                val = row[raw_columns.index(c)] if c in raw_columns else ""
                cells[j].markdown(html.escape("" if val is None else str(val)))
            if has_edit:
                with cells[n]:
                    form = entities_mod.edit_form_from_row(
                        spec, raw_columns, row, fk_cols=fk_cols
                    )
                    if form is None:
                        cells[n].write("")
                        continue
                    pk = (
                        row[raw_columns.index(id_col)]
                        if id_col in raw_columns
                        else r_idx
                    )
                    if st.button(
                        "Edit",
                        key=f"edit-list-{panel_idx}-{pk}",
                        help="Edit this row",
                    ):
                        form["refresh_panel"] = panel_idx
                        st.session_state["confirm_pending"] = {"form": form}
                        st.rerun(scope="fragment")


def _render_panels() -> None:
    """Render all result cards. Lives inside the panels fragment so every
    interaction (✏️ edit / ✕ close, etc.) reruns only this section, not the
    whole page."""
    editing = st.session_state.get("edit_target")

    # After an in-list edit was saved, re-run that panel's query so the list
    # shows the fresh values.
    refresh_idx = st.session_state.pop("refresh_panel", None)
    if (
        refresh_idx is not None
        and 0 <= refresh_idx < len(st.session_state.panels)
    ):
        p = st.session_state.panels[refresh_idx]
        if p.get("queries"):
            sql = _last_sql(p["queries"])
            if sql:
                try:
                    p["columns"], p["rows"], _ = engine.run_readonly(sql)
                except Exception:
                    pass
        # Re-apply any active sort after a data refresh.
        sort_col = p.get("sort_col")
        if (
            sort_col
            and isinstance(p.get("rows"), list)
            and p.get("columns")
            and sort_col in p["columns"]
        ):
            _sort_rows(
                p["rows"],
                p["columns"].index(sort_col),
                p.get("sort_dir", 1) == -1,
            )

    for i, panel in enumerate(st.session_state.panels):
        with st.container(border=True, key=f"result-card-{i}"):
            hcol, bcol = st.columns([0.80, 0.20])
            with hcol:
                st.subheader(
                    _make_title(panel.get("base_question") or panel["question"])
                )
            with bcol:
                ecol, ccol = st.columns(2)
                with ecol:
                    if not panel.get("empty"):
                        is_target = editing == i
                        if st.button(
                            "✓" if is_target else "✏️",
                            key=f"edit-panel-{i}",
                            help="Update this panel with your next question",
                        ):
                            # Toggle: clicking again cancels the edit target.
                            st.session_state["edit_target"] = None if is_target else i
                            st.rerun(scope="fragment")
                with ccol:
                    if st.button(
                        "✕", key=f"close-panel-{i}", help="Remove this panel"
                    ):
                        if editing == i:
                            st.session_state["edit_target"] = None
                        elif editing is not None and editing > i:
                            st.session_state["edit_target"] = editing - 1
                        del st.session_state.panels[i]
                        st.rerun(scope="fragment")
            if panel.get("empty"):
                st.caption("This panel is empty — type a question below to fill it.")
            else:
                if editing == i:
                    st.caption(
                        "✏️ Editing this panel — your next question will update it."
                    )
                if panel.get("flash"):
                    st.success(panel["flash"])
                rows = panel.get("rows") or []
                columns = panel.get("columns") or []
                spec = entities_mod.detect_entity(
                    ENTITY_SPECS, _last_sql(panel.get("queries")), columns
                )
                if len(rows) > 1 and columns:
                    # Multiple rows (including explicit list requests) -> a table.
                    if spec:
                        cols, labels = entities_mod.project_list(spec, columns)
                    else:
                        cols, labels = columns, columns
                    _render_list_table(spec, columns, cols, labels, rows, i)
                elif len(rows) == 1 and columns:
                    # A single result (e.g. details of one item) -> a
                    # field-name-on-the-left / value-on-the-right table.
                    if spec:
                        detail_cols = entities_mod.project_detail(spec, columns)
                        idx = [columns.index(c) for c in detail_cols]
                        _render_detail_table(
                            detail_cols, [rows[0][i] for i in idx]
                        )
                    else:
                        _render_detail_table(columns, rows[0])
                else:
                    # No structured rows -> the answer text.
                    st.markdown(_strip_markdown_tables(panel["answer"]))
                if panel.get("chart") and panel.get("rows"):
                    render_chart(panel["chart"], panel["rows"], panel["columns"])
                # SQL debug expander only when the sidebar toggle is enabled.
                if st.session_state.get("show_sql_debug"):
                    render_sql_debug(panel.get("queries") or [])


def _render_chat_panel() -> str | None:
    """Render the right-docked chat window.

    Positioned fixed to the right edge via CSS (a dock, not a floating card).
    Shows a scrollable conversation transcript + the chat input; returns the
    submitted prompt (or None). Data results render as panels, not here.
    """
    with st.container(key="chat-panel"):
        hcol, xcol = st.columns([0.72, 0.28])
        with hcol:
            st.subheader("💬 Assistant")
        with xcol:
            st.write("")
            if st.button("✖", key="collapse-chat", help="Collapse the chat panel"):
                st.session_state["chat_visible"] = False
                st.rerun(scope="fragment")
        st.caption("Ask questions here — results render as panels on the left.")
        with st.container(key="chat-history"):
            msgs = st.session_state.get("chat_messages", [])
            if not msgs:
                st.caption("Ask a question below to get started.")
            for msg in msgs:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
        return st.chat_input("Ask about Northwind…", key="chat_input")


@st.fragment
# The whole page body lives in ONE fragment so a new prompt, a panel button, or
# a chat toggle reruns only this section — the sidebar stays untouched.
def panels_section() -> None:
    chat_visible = st.session_state.get("chat_visible", True)

    if chat_visible:
        # Dock the chat panel fixed to the right edge; the main content
        # reserves room for it (a dock, not a floating card).
        st.markdown(
            "<style>"
            "[data-testid='stMainBlockContainer'] { "
            "margin-left: 0 !important; "
            "margin-right: 380px !important; "
            "max-width: none !important; "
            "width: auto !important; "
            "} "
            "</style>",
            unsafe_allow_html=True,
        )

    h1, h2, h3 = st.columns([0.68, 0.16, 0.16])
    with h1:
        st.title("🗄️ GenUI · Northwind")
    with h2:
        st.write("")
        if st.button(
            "➕ Add panel",
            key="add-panel-btn",
            help="Add an empty panel to the page",
        ):
            st.session_state["edit_target"] = None
            st.session_state.panels.append(_empty_panel())
            st.rerun(scope="fragment")
    with h3:
        st.write("")
        if st.button(
            "💬 Chat" if not chat_visible else "💬",
            key="toggle-chat",
            help="Show or hide the chat panel",
        ):
            st.session_state["chat_visible"] = not chat_visible
            st.rerun(scope="fragment")

    st.caption(
        "Natural-language analytics over the Northwind database. "
        "Ask questions in the chat panel on the right — results render "
        "here as live panels. Use the Add panel button (or say "
        "\"add a panel with …\") to add another."
    )

    if not st.session_state.panels:
        st.info(
            "Ask a question in the chat panel — results render here as panels."
        )

    _render_panels()

    prompt = None
    if chat_visible:
        prompt = _render_chat_panel()

    # Show any one-shot toast (e.g. update applied) and open the confirmation
    # popup once if a data change was just proposed.
    _show_pending_toast()
    _maybe_open_confirm_dialog()

    if prompt:
        chat = st.session_state.setdefault("chat_messages", [])
        chat.append({"role": "user", "content": prompt})
        panels = st.session_state.panels
        edit_idx = st.session_state.get("edit_target")
        # A NEW panel (or a fresh question for an edited panel) is an
        # independent topic: reset the model's conversational context so it
        # doesn't echo the previous panel's data into the new one.
        if (
            edit_idx is not None
            and 0 <= edit_idx < len(panels)
            and not panels[edit_idx].get("empty")
        ):
            new_topic = not _is_followup(prompt)
        elif panels and panels[-1].get("empty"):
            new_topic = True  # filling a fresh empty panel
        elif _is_add_panel(prompt) or not panels:
            new_topic = True  # explicitly a new panel, or the very first query
        else:
            new_topic = False  # a follow-up on the last panel
        if new_topic:
            engine.reset_session()

        result = _run_prompt(prompt)
        answer = ""
        if result and not result.cancelled:
            if result.error:
                answer = f"⚠️ {result.error}"
            else:
                answer = _sanitize_answer(result.answer)
            panel = {
                "question": prompt,
                "answer": answer,
                "queries": result.queries,
                "chart": result.chart,
                "columns": result.columns,
                "rows": result.rows,
                "pending_update": result.pending_update,
                "flash": None,
            }
            panels = st.session_state.panels
            edit_idx = st.session_state.get("edit_target")
            if result.pending_update:
                # A proposed data change: NO result panel — show a plain-language
                # confirmation popup; the outcome is reported as a toast.
                st.session_state["edit_target"] = None
                st.session_state["confirm_pending"] = {
                    "question": _confirm_question(prompt),
                    "sql": result.pending_update["sql"],
                    "affected": result.pending_update.get("affected"),
                    "form": result.pending_update.get("form"),
                }
            elif result.rows:
                # Data was returned -> render it as a panel.
                if (
                    edit_idx is not None
                    and 0 <= edit_idx < len(panels)
                    and not panels[edit_idx].get("empty")
                ):
                    # Update the panel the user explicitly selected with ✏️.
                    base = panels[edit_idx].get("base_question")
                    if base is None or not _is_followup(prompt):
                        base = prompt
                    panel["base_question"] = base
                    panels[edit_idx] = panel
                    st.session_state["edit_target"] = None
                else:
                    # No active edit target: normal fill / add / update-last logic.
                    if panels and panels[-1].get("empty"):
                        # Fill the empty placeholder panel created by the Add panel button.
                        panel["base_question"] = prompt
                        panels[-1] = panel
                    elif _is_add_panel(prompt) or not panels:
                        # New panel (explicitly requested, or it's the very first one).
                        panel["base_question"] = prompt
                        panels.append(panel)
                    else:
                        # Update the last panel, keeping its original title for follow-ups.
                        last = panels[-1]
                        base = last.get("base_question")
                        if base is None or not _is_followup(prompt):
                            base = prompt
                        panel["base_question"] = base
                        panels[-1] = panel
                    st.session_state["edit_target"] = None
            else:
                # No data rows -> no panel; the plain-text answer is shown in
                # the chat only.
                st.session_state["edit_target"] = None
        else:
            answer = "⚠️ Query cancelled or interrupted."

        # Keep a scrollable conversation transcript in the chat panel. The data
        # itself is rendered as a panel, so the chat only tells the user it was
        # retrieved (avoiding duplication). The full answer is shown in the chat
        # only when there is no panel (no data rows, errors, or update notes).
        if result and not result.cancelled:
            if result.pending_update:
                note = "✏️ Proposed a data change — please confirm in the popup."
            elif result.error:
                note = f"⚠️ {result.error}"
            elif result.rows:
                note = (
                    f"✅ Retrieved {len(result.rows)} row(s) — "
                    "the result is shown in the panel on the left."
                )
            else:
                note = _strip_markdown_tables(answer)
        else:
            note = _strip_markdown_tables(answer)
        chat.append({"role": "assistant", "content": note})
        # Redraw only this section with the updated panels + chat.
        st.rerun(scope="fragment")


panels_section()
