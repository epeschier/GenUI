"""Introspect the SQLite database and render a schema description for the LLM.

The LLM never guesses table/column names: it only ever sees the real schema
produced by this module, so its SQL is grounded in what actually exists.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field


@dataclass
class ColumnInfo:
    name: str
    type: str
    pk: int = 0
    notnull: int = 0
    default: str | None = None


@dataclass
class ForeignKey:
    from_col: str
    to_table: str
    to_col: str


@dataclass
class TableInfo:
    name: str
    columns: list[ColumnInfo]
    foreign_keys: list[ForeignKey] = field(default_factory=list)
    row_count: int = 0


@dataclass
class Schema:
    tables: dict[str, TableInfo] = field(default_factory=dict)
    views: list[str] = field(default_factory=list)


# Semantic notes that save the LLM from the classic Northwind foot-guns.
# These are specific to this dataset and are appended to the schema text.
SEMANTIC_HINTS: dict[str, str] = {
    "Order Details": (
        'Line-item table: one row per product per order. '
        'Revenue for a line = UnitPrice * Quantity * (1 - Discount). '
        'Discount is a fraction between 0 and 1 (e.g. 0.15 = 15%). '
        'The table name contains a space, so always quote it as "Order Details".'
    ),
    "Orders": (
        "OrderDate is when the order was PLACED; ShippedDate is when it was "
        "SHIPPED. If the user asks about shipments, or asks for a 'date' in "
        "the context of shipped orders, filter on and display ShippedDate."
    ),
    "Products": (
        "Discontinued is stored as TEXT: '0' means no, '1' means yes."
    ),
}


def load_schema(db_path: str) -> Schema:
    """Read tables, columns, foreign keys and row counts from the DB (read-only)."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        objects = cur.execute(
            "SELECT name, type FROM sqlite_master "
            "WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' "
            "ORDER BY type, name"
        ).fetchall()

        schema = Schema()
        for name, kind in objects:
            if kind == "view":
                schema.views.append(name)
                continue
            cols = [
                ColumnInfo(
                    name=c[1],
                    type=c[2],
                    pk=c[5],
                    notnull=c[3],
                    default=c[4],
                )
                for c in cur.execute(f'PRAGMA table_info("{name}")').fetchall()
            ]
            fks = [
                ForeignKey(from_col=f[3], to_table=f[2], to_col=f[4])
                for f in cur.execute(f'PRAGMA foreign_key_list("{name}")').fetchall()
            ]
            count = cur.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
            schema.tables[name] = TableInfo(
                name=name, columns=cols, foreign_keys=fks, row_count=count
            )
        return schema
    finally:
        con.close()


def _render_table(table: TableInfo) -> str:
    lines = [f"TABLE {table.name}  ({table.row_count:,} rows)"]
    for c in table.columns:
        tags = []
        if c.pk:
            tags.append("PK")
        if c.notnull:
            tags.append("NOT NULL")
        tag_str = f"  [{', '.join(tags)}]" if tags else ""
        default_str = f"  default={c.default}" if c.default else ""
        lines.append(f"  - {c.name}: {c.type}{tag_str}{default_str}")
    for fk in table.foreign_keys:
        lines.append(
            f"  - FK: {table.name}.{fk.from_col} -> {fk.to_table}.{fk.to_col}"
        )
    return "\n".join(lines)


def schema_to_prompt_text(schema: Schema, include_views: bool = True) -> str:
    """Render the schema as a compact text block for the LLM system prompt."""
    parts = [
        "You can query an SQLite database with the following schema. "
        "Use EXACTLY these table and column names."
    ]
    for table in schema.tables.values():
        parts.append(_render_table(table))
        hint = SEMANTIC_HINTS.get(table.name)
        if hint:
            parts.append(f"    (note: {hint})")

    if include_views and schema.views:
        parts.append("\nAvailable views (pre-built queries you may use instead of writing JOINs):")
        parts.append(", ".join(schema.views))

    return "\n\n".join(parts)


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/northwind.db"
    print(schema_to_prompt_text(load_schema(path)))
