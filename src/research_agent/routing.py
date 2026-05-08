"""Conditional routing after the critic."""

from __future__ import annotations

from research_agent.config import load_settings
from research_agent.state import AgentState


def verdict_is_pass(critique: str) -> bool:
    """True if a VERDICT line explicitly says PASS."""
    if not critique:
        return False
    for raw in critique.splitlines():
        line = raw.strip()
        if line.upper().startswith("VERDICT:"):
            value = line.split(":", 1)[1].strip().upper()
            return value == "PASS"
    return False


def route_after_critic(state: AgentState) -> str:
    """Return conditional edge label: \"finalize\" or \"rewrite\"."""
    critique = state.get("critique") or ""
    if verdict_is_pass(critique):
        return "finalize"

    cfg = load_settings()
    retries = state.get("retry_count", 0)
    if retries >= cfg.max_rewrite_rounds:
        return "finalize"
    return "rewrite"
