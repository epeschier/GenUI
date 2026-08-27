"""CLI test harness for the query engine (no UI needed).

Usage:
    python scripts/test_query.py "your question"
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from query_engine import DEFAULT_MODEL, QueryEngine, ping_ollama  # noqa: E402


def main() -> int:
    if not ping_ollama():
        print("ERROR: Ollama server not reachable. Is the Ollama app running?")
        return 1

    question = " ".join(sys.argv[1:]) or "Which customer has placed the most orders?"
    model = sys.argv[1] if len(sys.argv) > 2 and sys.argv[1].startswith("--model=") else DEFAULT_MODEL
    engine = QueryEngine(model=model)

    print(f"Model: {engine.model}")
    print(f"Q: {question}\n")
    result = engine.ask(question)

    if result.error:
        print(f"ERROR: {result.error}")
        return 2

    print(f"A: {result.answer}\n")
    if result.chart:
        print(f"CHART: {result.chart}\n")
    if result.sql:
        print(f"SQL:\n{result.sql}\n")
    if result.columns:
        print(f"COLUMNS: {result.columns}")
        for r in (result.rows or [])[:10]:
            print("  ", r)
        if len(result.rows or []) > 10:
            print(f"  ... ({len(result.rows)} rows total)")
    print(f"\n(attempts: {result.attempts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
