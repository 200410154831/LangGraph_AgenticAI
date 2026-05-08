"""Compile the LangGraph research agent."""

from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from research_agent.config import Settings, load_settings
from research_agent.llm import build_chat_invoker
from research_agent.nodes import (
    critic_node,
    final_node,
    planner_node,
    research_node,
    rewrite_node,
)
from research_agent.routing import route_after_critic
from research_agent.state import AgentState


def build_app(settings: Settings | None = None):
    """Build and compile the Stateful graph."""
    cfg = settings or load_settings()
    chat = build_chat_invoker(cfg)

    graph = StateGraph(AgentState)

    graph.add_node("planner", partial(planner_node, chat=chat))
    graph.add_node("research", partial(research_node, chat=chat))
    graph.add_node("critic", partial(critic_node, chat=chat))
    graph.add_node("rewrite", partial(rewrite_node, chat=chat))
    graph.add_node("final", partial(final_node, settings=cfg))

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "research")
    graph.add_edge("research", "critic")

    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "finalize": "final",
            "rewrite": "rewrite",
        },
    )
    graph.add_edge("rewrite", "critic")
    graph.add_edge("final", END)

    return graph.compile()
