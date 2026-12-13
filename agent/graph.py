"""Builds and compiles the full LangGraph StateGraph with MemorySaver and InMemoryStore."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agent.memory_store import create_store
from agent.nodes import (
    analyze_batch_node,
    approve_plan_node,
    clarification_limit_node,
    clarify_node,
    collect_tool_results_node,
    deduplicate_node,
    dispatch_batches,
    fetch_agent_node,
    generate_report_node,
    increment_retry_node,
    merge_analysis_node,
    parse_and_check_node,
    plan_rejected_node,
    plan_search_node,
    prepare_analysis_node,
    route_after_approve_plan,
    route_after_dedup,
    route_after_fetch_agent,
    route_after_parse,
    route_after_plan,
)
from agent.state import ScoutState
from tools.jobs_api import fetch_adzuna_jobs


def build_graph(checkpointer=None, store=None):
    """Create and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)
    tool_node = ToolNode([fetch_adzuna_jobs])

    # Register all nodes
    builder.add_node("intake", parse_and_check_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("clarification_limit", clarification_limit_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("plan_rejected", plan_rejected_node)
    builder.add_node("fetch_agent", fetch_agent_node)
    builder.add_node("tools", tool_node)
    builder.add_node("collect_results", collect_tool_results_node)
    builder.add_node("deduplicate", deduplicate_node)
    builder.add_node("increment_retry", increment_retry_node)
    builder.add_node("prepare_analysis", prepare_analysis_node)
    builder.add_node("analyze_batch", analyze_batch_node)
    builder.add_node("merge_analysis", merge_analysis_node)
    builder.add_node("generate_report", generate_report_node)

    # Wire edges & conditional branches
    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_parse,
        {
            "clarify": "clarify",
            "clarification_limit": "clarification_limit",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify", "intake")
    builder.add_edge("clarification_limit", END)

    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {
            "approve_plan": "approve_plan",
            "fetch_agent": "fetch_agent",
        },
    )
    builder.add_conditional_edges(
        "approve_plan",
        route_after_approve_plan,
        {
            "fetch_agent": "fetch_agent",
            "approve_plan": "approve_plan",
            "plan_rejected": "plan_rejected",
        },
    )
    builder.add_edge("plan_rejected", END)

    builder.add_conditional_edges(
        "fetch_agent",
        route_after_fetch_agent,
        {
            "tools": "tools",
            "collect_results": "collect_results",
        },
    )
    builder.add_edge("tools", "fetch_agent")
    builder.add_edge("collect_results", "deduplicate")

    builder.add_conditional_edges(
        "deduplicate",
        route_after_dedup,
        {
            "retry_search": "increment_retry",
            "analyze": "prepare_analysis",
        },
    )
    builder.add_edge("increment_retry", "plan_search")

    # Parallel map-reduce via LangGraph Send API
    builder.add_conditional_edges(
        "prepare_analysis",
        dispatch_batches,
        ["analyze_batch", "merge_analysis"],
    )
    builder.add_edge("analyze_batch", "merge_analysis")
    builder.add_edge("merge_analysis", "generate_report")
    builder.add_edge("generate_report", END)

    memory = checkpointer if checkpointer is not None else MemorySaver()
    active_store = store if store is not None else create_store()
    return builder.compile(checkpointer=memory, store=active_store)
