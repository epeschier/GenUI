# GenUI — Northwind + Local LLM (Proof of Concept)

Ask questions in natural language about the **Northwind** database.
A **local LLM** (Ollama + `qwen2.5:7b`) converts the question to SQL.
A **guardrail layer** validates and executes the SQL safely (read-only, SELECT-only, row-capped),
then the answer is returned to the chat.

**Follow-ups work**: the engine keeps the conversation context, so after seeing a
list you can say *"add the units in stock to this list"* or *"only show the ones
in stock"* and it will re-run an updated query. Use the **New conversation**
button to reset the context.

**Charts work**: ask *"show a bar chart of the top 10 products by stock"* and the
model calls a second tool, `visualize`, which returns a validated chart spec
(`bar` / `line` / `pie` / `table`). The UI renders it as an interactive Plotly
chart. The spec is validated against the actual result columns, so the model
can't point a chart at a column that doesn't exist.

## Architecture

```
User question
   │
   ▼
Streamlit chat UI (app.py)
   │
   ▼
Query Engine (query_engine.py)
   │   ┌─────────────────────────────┐
   ├──►│ Ollama — local LLM          │  schema + few-shot examples → SQL (tool call)
   │   └─────────────────────────────┘
   │                │ SQL
   │                ▼
   │   Guardrail Layer (guard.py)     validate: read-only, SELECT-only, LIMIT, parse-check
   │                │
   │                ▼
   │   northwind.db (SQLite, read-only connection)
   │                │ rows
   │   ┌────────────┴───────────┐
   └──►│ answer + data → table  │  error → fed back to LLM for retry (self-healing)
       └────────────────────────┘
```

## Setup

1. Install Ollama and pull a model:
   ```
   ollama pull qwen2.5:7b
   ```
2. Create a virtual environment and install dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   pip install -r requirements.txt
   ```
3. Make sure the Northwind database is at `data\northwind.db` (already included).

## Run

Start the chat UI:

```
streamlit run src\app.py
```

Or test the pipeline from the command line:

```
python scripts\test_query.py "Which customer has placed the most orders?"
python scripts\test_query.py "What were total sales in 2023 by month?"
python scripts\test_query.py "List the 10 most expensive products still in stock"
```

## Project layout

```
data\northwind.db        SQLite database (read-only)
src\schema.py            DB introspection → schema text for the LLM prompt
src\guard.py             SQL validation + safe read-only execution (the "layer")
src\query_engine.py      LLM tool-calling loop: question → SQL → guard → answer
src\app.py               Streamlit page UI (input pinned to bottom, results above)
assets\style.css         Custom CSS injected into the app (edit + refresh browser)
.streamlit\config.toml   Base theme (colors / font) — needs a server restart
scripts\test_query.py    CLI test harness (no UI)
```

## Styling the UI

Three ways, in increasing power:

1. **Base theme** — `.streamlit\config.toml` sets the primary color, background,
   text color and font. Restart the server after editing it.
2. **Custom CSS** — `assets\style.css` is injected into the page on every run.
   Edit it and just refresh the browser. It already styles the page background,
   font (Inter), the result card (`.st-key-result-card`), the question heading,
   markdown tables, buttons, sidebar and the pinned chat input. Use the CSS
   variables at the top (`--genui-primary`, etc.) to re-theme quickly.
3. **Component tweaks** — wrap content in `st.container(border=True, key="...")`
   and target the generated `st-key-<name>` class, as done for the result card.
