"""Typed shared state for the LangGraph workflow."""

from __future__ import annotations

from typing import NotRequired, TypedDict


class AgentState(TypedDict):
    """Shared agent memory passed between nodes."""

    query: str
    retry_count: int

    plan: NotRequired[str]
    draft: NotRequired[str]
    critique: NotRequired[str]
    final_answer: NotRequired[str]
