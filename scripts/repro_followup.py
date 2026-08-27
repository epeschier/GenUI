"""Reproduce the reported bug: a follow-up 'add a panel with ...' that echoes
the previous answer inside the new result.

Mimics the app: for an "add a panel" (new-topic) question, the session context
is reset before asking.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from query_engine import QueryEngine  # noqa: E402

engine = QueryEngine()

r1 = engine.ask("show the names of the top 10 products")
print("=== Q1 ===")
print("ANSWER:", repr(r1.answer))
print("COLUMNS:", r1.columns)
print("ROWS:", r1.rows)
print("SESSION_MESSAGES:", [m.get("role") for m in engine._session_messages])
print()

# Mimic app: "add a panel with ..." -> new topic -> reset session.
engine.reset_session()

r2 = engine.ask("add a panel with the details of ipoh coffee")
print("=== Q2 (with session reset) ===")
print("ANSWER:", repr(r2.answer))
print("COLUMNS:", r2.columns)
print("ROWS:", r2.rows)
print("ATTEMPTS:", r2.attempts)
print()

leaked = "côte de blaye" in (r2.answer or "").lower() or "thüringer" in (r2.answer or "").lower()
print("Q2 echoed previous top-10 list:", leaked)
print("Q2 fetched data (has rows):", bool(r2.rows))
