"""Per-entity presentation + edit requirements.

Each entity lives in a small markdown file (``entities/<name>.md``) whose YAML
front-matter is the machine-readable contract, and whose body is human-readable
documentation. The front-matter is the SINGLE SOURCE OF TRUTH for:

  * ``display.list``    — which columns (and in what order, with what labels) to
                          show when the user asks for a *list* of the entity.
  * ``display.detail``  — which columns to show for a single-item *detail* view.
  * ``edit.editable``   — the fields the user is allowed to change (and how to
                          render them: text/number/... + validation).
  * ``edit.readonly``   — the fields that may never be changed.

Two consumers use this module:

  1. The query engine injects a compact "entity display rules" block into the
     LLM system prompt (so the model writes the right SELECT projection).
  2. The Streamlit app re-projects / re-orders / re-labels returned columns
     deterministically, so the presentation contract holds even if the model
     drifts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from guard import execute_readonly, parse_update, sql_literal

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENTITIES_DIR = ROOT / "entities"


@dataclass
class DisplayColumn:
    col: str
    label: str


@dataclass
class EditField:
    col: str
    type: str = "text"          # text | number | integer
    label: str | None = None
    required: bool = False
    min: float | None = None
    max: float | None = None


@dataclass
class EntitySpec:
    entity: str
    table: str
    id: str | None = None
    list_editable: bool = False
    display_list: list[DisplayColumn] = field(default_factory=list)
    display_detail: list[str] = field(default_factory=list)
    edit_editable: list[EditField] = field(default_factory=list)
    edit_readonly: list[str] = field(default_factory=list)
    prose: str = ""

    # Cached set of column names the spec knows about (for entity detection).
    def known_columns(self) -> set[str]:
        cols = {c.col for c in self.display_list}
        cols.update(self.display_detail)
        cols.update(f.col for f in self.edit_editable)
        cols.update(self.edit_readonly)
        if self.id:
            cols.add(self.id)
        return cols


def _frontmatter(text: str) -> tuple[dict, str]:
    """Split YAML front-matter (``--- ... ---``) from the markdown body."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    fm = text[3:end]
    body = text[end + 4:].lstrip("\n")
    data = yaml.safe_load(fm) or {}
    return data, body


def _as_display_columns(items) -> list[DisplayColumn]:
    cols: list[DisplayColumn] = []
    for item in items or []:
        if isinstance(item, str):
            cols.append(DisplayColumn(col=item, label=item))
        elif isinstance(item, dict):
            col = str(item.get("col", "")).strip()
            if col:
                cols.append(
                    DisplayColumn(col=col, label=str(item.get("label") or col))
                )
    return cols


def _as_strings(items) -> list[str]:
    return [str(x).strip() for x in (items or []) if str(x).strip()]


def _as_edit_fields(items) -> list[EditField]:
    fields: list[EditField] = []
    for item in items or []:
        if isinstance(item, str):
            fields.append(EditField(col=item))
        elif isinstance(item, dict):
            col = str(item.get("col", "")).strip()
            if not col:
                continue
            fields.append(
                EditField(
                    col=col,
                    type=str(item.get("type") or "text"),
                    label=item.get("label"),
                    required=bool(item.get("required", False)),
                    min=item.get("min"),
                    max=item.get("max"),
                )
            )
    return fields


def parse_entity_file(path: Path) -> EntitySpec:
    """Parse one ``entities/*.md`` file into an EntitySpec."""
    text = path.read_text(encoding="utf-8")
    data, body = _frontmatter(text)

    table = str(data.get("table", "")).strip()
    if not table:
        raise ValueError(f"{path.name}: missing required 'table' key in front-matter")

    display = data.get("display") or {}
    edit = data.get("edit") or {}

    return EntitySpec(
        entity=str(data.get("entity") or table),
        table=table,
        id=str(data.get("id") or "").strip() or None,
        list_editable=bool(data.get("list_editable", False)),
        display_list=_as_display_columns(display.get("list")),
        display_detail=_as_strings(display.get("detail")),
        edit_editable=_as_edit_fields(edit.get("editable")),
        edit_readonly=_as_strings(edit.get("readonly")),
        prose=body.strip(),
    )


def load_entities(entities_dir: Path | str = DEFAULT_ENTITIES_DIR) -> dict[str, EntitySpec]:
    """Load every ``*.md`` file in the entities dir, keyed by table name."""
    entities_dir = Path(entities_dir)
    specs: dict[str, EntitySpec] = {}
    if not entities_dir.is_dir():
        return specs
    for path in sorted(entities_dir.glob("*.md")):
        spec = parse_entity_file(path)
        specs[spec.table] = spec
    return specs


def entity_display_rules(specs: dict[str, EntitySpec]) -> str:
    """Render a compact prompt block telling the LLM the per-entity projections."""
    if not specs:
        return ""
    lines = [
        "Entity display rules — when the user asks for a LIST or the DETAILS "
        "of one of these entities, SELECT exactly these columns in this order:"
    ]
    for spec in specs.values():
        list_cols = [c.col for c in spec.display_list]
        if spec.list_editable and spec.id and spec.id not in list_cols:
            list_cols.append(spec.id)
        if list_cols:
            lst = ", ".join(list_cols)
        else:
            lst = "(all columns)"
        if spec.display_detail:
            det = ", ".join(spec.display_detail)
        else:
            det = "all columns"
        lines.append(
            f"- {spec.table}: list -> {lst}; details -> {det}."
        )
        if spec.list_editable and spec.id:
            lines.append(
                f"  ({spec.id} is row-identity only and is hidden in the UI — "
                "always include it in list queries so each row can be edited.)"
            )
        if spec.edit_readonly:
            lines.append(
                f"  (read-only fields for {spec.table}: "
                f"{', '.join(spec.edit_readonly)} — never UPDATE these.)"
            )
    return "\n".join(lines)


def _table_in_sql(sql: str, table: str) -> bool:
    """True if ``table`` is referenced (FROM/JOIN/etc.) in the SQL."""
    return re.search(rf"\b{re.escape(table)}\b", sql, re.IGNORECASE) is not None


def detect_entity(
    specs: dict[str, EntitySpec], sql: str | None, columns: list[str] | None
) -> EntitySpec | None:
    """Resolve a result to a single entity spec, or None if ambiguous.

    Returns a spec only when (a) the SQL references EXACTLY ONE entity table,
    and (b) EVERY result column is a known column of that entity. JOIN results
    (which surface other tables' columns or aggregates like COUNT/Revenue) and
    results with derived columns therefore fall through to the default (raw)
    rendering rather than being mis-projected.
    """
    if not specs or not sql or not columns:
        return None
    matched = [s for s in specs.values() if _table_in_sql(sql, s.table)]
    if len(matched) != 1:
        return None
    spec = matched[0]
    if all(c in spec.known_columns() for c in columns):
        return spec
    return None


def project_list(
    spec: EntitySpec, columns: list[str]
) -> tuple[list[str], list[str]]:
    """Return (ordered columns, labels) for a multi-row list view.

    Spec columns come first (renamed to their labels); any extra returned
    columns are kept after them with their raw names (never silently dropped).
    """
    ordered_cols: list[str] = []
    ordered_labels: list[str] = []
    seen: set[str] = set()
    for dc in spec.display_list:
        if dc.col in columns and dc.col not in seen:
            ordered_cols.append(dc.col)
            ordered_labels.append(dc.label)
            seen.add(dc.col)
    for c in columns:
        if c not in seen:
            ordered_cols.append(c)
            ordered_labels.append(c)
            seen.add(c)
    return ordered_cols, ordered_labels


def project_detail(spec: EntitySpec, columns: list[str]) -> list[str]:
    """Return the (ordered) columns for a single-row detail view.

    Uses ``display.detail`` when defined; otherwise falls back to the original
    column order unchanged.
    """
    if not spec.display_detail:
        return list(columns)
    return [c for c in spec.display_detail if c in columns]


def check_update_allowed(
    specs: dict[str, EntitySpec], sql: str
) -> tuple[bool, str]:
    """Enforce the per-entity editable allowlist on an UPDATE.

    Returns (ok, message). When the target table has no spec, or the statement
    cannot be parsed, it is allowed (the structural guardrail already ran).
    """
    parsed = parse_update(sql)
    if not parsed:
        return True, ""
    spec = specs.get(parsed["table"])
    if not spec:
        return True, ""
    if not spec.edit_editable:
        return (
            False,
            f"Table {spec.table} has no editable fields defined; "
            "this change is not allowed.",
        )
    editable = {f.col for f in spec.edit_editable}
    for col in parsed["set"]:
        if col not in editable:
            return (
                False,
                f"Column '{col}' of table {spec.table} is read-only. "
                f"Only these fields can be edited: {', '.join(sorted(editable))}.",
            )
    return True, ""


def fk_columns(db_path: str, table: str) -> set[str]:
    """Foreign-key column names for a table, read from the DB schema."""
    import schema as schema_mod
    try:
        schema = schema_mod.load_schema(db_path)
    except Exception:
        return set()
    ti = schema.tables.get(table)
    if not ti:
        return set()
    return {fk.from_col for fk in ti.foreign_keys}


def _popup_fields(
    spec: EntitySpec, current: dict, fk_cols: set[str]
) -> tuple[list[str], list[EditField]]:
    """(readonly cols, editable fields) to show in an edit popup.

    Primary and foreign keys are NEVER shown in the popup: they are hidden
    from the read-only display AND from the editable inputs. (The primary key
    is still used internally to target the row.)
    """
    readonly: list[str] = []
    seen: set[str] = set()
    for col in spec.edit_readonly:
        if (
            col in current
            and col not in seen
            and col != spec.id
            and col not in fk_cols
        ):
            readonly.append(col)
            seen.add(col)
    editable = [
        f
        for f in spec.edit_editable
        if f.col in current and f.col != spec.id and f.col not in fk_cols
    ]
    return readonly, editable


def build_edit_form_data(
    specs: dict[str, EntitySpec],
    sql: str,
    db_path: str,
    max_rows: int = 200,
) -> dict | None:
    """Build the structured data for a generated edit form, or None.

    Only succeeds when the UPDATE targets a single row of an entity with a
    spec: the form needs the current row (to identify the record and show
    read-only fields) and the parsed SET values (to pre-fill the inputs).
    Multi-row updates, unparseable statements, and entities without a spec
    fall back to the plain confirmation popup.
    """
    parsed = parse_update(sql)
    if not parsed or not parsed["where"]:
        return None
    spec = specs.get(parsed["table"])
    if not spec:
        return None

    # Read back the row(s) the UPDATE will touch (read-only connection).
    try:
        cols, rows, _ = execute_readonly(
            db_path,
            f'SELECT * FROM {parsed["table"]} WHERE {parsed["where"]} LIMIT 2',
            max_rows=2,
        )
    except Exception:
        return None
    if len(rows) != 1:
        return None

    current = dict(zip(cols, rows[0]))

    readonly, editable = _popup_fields(
        spec, current, fk_columns(db_path, parsed["table"])
    )
    proposed = {
        col: val
        for col, val in parsed["set"].items()
        if any(f.col == col for f in editable)
    }

    return {
        "table": parsed["table"],
        "entity": spec.entity,
        "editable": editable,
        "readonly": readonly,
        "current": current,
        "proposed": proposed,
        "where": parsed["where"],
    }


def edit_form_from_row(
    spec: EntitySpec,
    columns: list[str],
    row: tuple,
    fk_cols: set[str] | None = None,
) -> dict | None:
    """Build an edit form for an existing row (the list's "Edit" button).

    The editable inputs are pre-filled with the row's CURRENT values (no
    proposal), and the row is targeted by its primary key (spec.id). Returns
    None when the entity has no id column or the row lacks it.
    """
    if not spec.id:
        return None
    current = dict(zip(columns, row))
    if spec.id not in current:
        return None

    readonly, editable = _popup_fields(spec, current, fk_cols or set())

    return {
        "table": spec.table,
        "entity": spec.entity,
        "editable": editable,
        "readonly": readonly,
        "current": current,
        "proposed": {},
        "where": f"{spec.id} = {sql_literal(current[spec.id])}",
    }
