"""LangGraph node functions: planner, research, critic, rewrite, final."""

from __future__ import annotations

from collections.abc import Callable

from research_agent.config import Settings
from research_agent.routing import verdict_is_pass
from research_agent.state import AgentState


def planner_node(state: AgentState, chat: Callable[..., str]) -> dict:
    user = f"""
You are a planning agent.

User question:
{state["query"]}

Create a concise numbered research plan (3–7 steps) the researcher can follow.
Be specific; avoid vague steps like "do research".
""".strip()
    plan = chat(user, system="You output clear, actionable research plans only.")
    return {"plan": plan}


def research_node(state: AgentState, chat: Callable[..., str]) -> dict:
    user = f"""
You are a research assistant.

User question:
{state["query"]}

Research plan:
{state.get("plan", "")}

Write a detailed draft answer. Cite uncertainties and assumptions explicitly.
Prefer structure with short sections and bullets where helpful.
""".strip()
    draft = chat(user, system="You write careful, substantive research drafts.")
    return {"draft": draft}


def critic_node(state: AgentState, chat: Callable[..., str]) -> dict:
    user = f"""
You are a critic agent evaluating a research draft for correctness,
completeness, and usefulness relative to the user question.

User question:
{state["query"]}

Draft:
{state.get("draft", "")}

Respond with EXACTLY this structure on the first lines:
VERDICT: PASS
(or)
VERDICT: FAIL

After the verdict line(s), explain weaknesses, missing citations/assumptions,
or factual risks. If PASS, keep the critique brief (1–3 sentences).

Use only PASS or FAIL in the verdict line (uppercase).
""".strip()
    critique = chat(
        user,
        system="You strictly follow the VERDICT format on the first line.",
        max_tokens=2048,
    )
    return {"critique": critique}


def rewrite_node(state: AgentState, chat: Callable[..., str]) -> dict:
    user = f"""
Improve the draft using the critique. Preserve factual humility:
mark uncertainty rather than hallucinating specifics.

User question:
{state["query"]}

Current draft:
{state.get("draft", "")}

Critique:
{state.get("critique", "")}

Output the full rewritten draft only (no preamble).
""".strip()
    new_draft = chat(user, system="You revise drafts thoughtfully and honestly.")
    next_retry = state.get("retry_count", 0) + 1
    return {"draft": new_draft, "retry_count": next_retry}


def final_node(state: AgentState, settings: Settings) -> dict:
    draft = state.get("draft", "")
    critique = state.get("critique", "")
    passed = verdict_is_pass(critique)
    capped = (
        state.get("retry_count", 0) >= settings.max_rewrite_rounds
        and not passed
    )
    prefix = ""
    if capped:
        prefix = (
            "[Note] Critic did not PASS within the rewrite budget; "
            "below is the latest draft.\n\n"
        )
    return {"final_answer": prefix + draft}
