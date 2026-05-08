#!/usr/bin/env python3
"""
Run the reflective research agent.

Setup:
  pip install -r requirements.txt
  Copy `.env.example` to `.env` and set DEEPSEEK_API_KEY.

Run from repository root:
  PowerShell:  $env:PYTHONPATH = "src"; python -m research_agent.main "Your question"
  cmd:         set PYTHONPATH=src && python -m research_agent.main "Your question"

Optional: pass no args to use a built-in sample query (still calls the live API).

Environment:
  DEEPSEEK_MODEL (default deepseek-v4-pro)
  MAX_REWRITE_ROUNDS (default 3); set to 0 to skip the rewrite loop
  DEEPSEEK_REASONING_EFFORT / DEEPSEEK_THINKING_ENABLED per DeepSeek docs
"""

from __future__ import annotations

import argparse
import sys

from research_agent.graph import build_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LangGraph DeepSeek reflective research agent",
    )
    parser.add_argument(
        "query",
        nargs="*",
        default=[],
        help="User question (optional; uses sample if omitted)",
    )
    args = parser.parse_args(argv)

    query = (
        " ".join(args.query).strip()
        or "简述 AI Agent 的发展趋势与主要瓶颈（条目式，侧重近因与可验证事实）。"
    )

    initial: dict = {"query": query, "retry_count": 0}
    print("=== Research Agent ===")
    print("Query:", query)
    print("--- Running graph ---")

    app = build_app()
    final_state = app.invoke(initial)

    print("\n--- Plan ---\n")
    print(final_state.get("plan", ""))
    print("\n--- Last critique ---\n")
    print(final_state.get("critique", ""))
    print("\n--- Retry count ---\n", final_state.get("retry_count", 0))
    print("\n--- Final answer ---\n")
    print(final_state.get("final_answer", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
