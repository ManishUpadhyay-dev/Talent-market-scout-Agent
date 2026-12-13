"""Regression tests for ScoutState and existing LangGraph workflow."""

from typing import get_type_hints
from unittest.mock import MagicMock, patch

from langgraph.types import Command

from agent.graph import build_graph
from agent.state import ScoutState
from schemas.report import (
    MarketInsight,
    ParsedRequest,
    ReportNarrativeOutput,
    SearchPlanOutput,
)


def _make_initial_state(user_request: str) -> ScoutState:
    return {
        "user_request": user_request,
        "role": None,
        "location": None,
        "experience": None,
        "work_type": None,
        "currency": None,
        "clarification_needed": False,
        "clarification_questions": [],
        "clarification_answers": [],
        "search_plan": [],
        "postings": [],
        "retry_count": 0,
        "analysis": None,
        "final_report": None,
        "final_report_markdown": None,
        "errors": [],
    }


def test_scout_state_typed_fields():
    hints = get_type_hints(ScoutState)
    expected_keys = {
        "user_request",
        "role",
        "location",
        "experience",
        "work_type",
        "currency",
        "clarification_needed",
        "clarification_questions",
        "clarification_answers",
        "search_plan",
        "postings",
        "retry_count",
        "analysis",
        "final_report",
        "final_report_markdown",
        "errors",
    }
    assert expected_keys.issubset(set(hints.keys()))


def test_graph_construction_nodes():
    graph = build_graph()
    node_names = set(graph.get_graph().nodes.keys())
    for required in {
        "intake",
        "clarify",
        "clarification_limit",
        "plan_search",
        "fetch_agent",
        "tools",
        "collect_results",
        "deduplicate",
        "increment_retry",
        "prepare_analysis",
        "analyze_batch",
        "merge_analysis",
        "generate_report",
    }:
        assert required in node_names


def test_clear_hiring_request_skips_clarification():
    parsed_mock = MagicMock()
    parsed_mock.invoke.return_value = ParsedRequest(
        role="Data Analyst",
        location="Bangalore",
        experience="Mid-level",
        work_type="Full-time",
        currency="INR",
        clarification_needed=False,
    )
    plan_mock = MagicMock()
    plan_mock.invoke.return_value = SearchPlanOutput(
        title_variations=["Data Analyst"],
        broadened_location="India",
        rationale="Direct match",
    )
    report_mock = MagicMock()
    report_mock.invoke.return_value = ReportNarrativeOutput(
        hiring_outlook="Competitive",
        summary="Strong demand for Data Analysts.",
        insights=[
            MarketInsight(
                title="SQL Demand",
                detail="SQL is widely requested.",
                confidence="High",
                evidence_count=20,
            )
        ],
        recommendations=["Lead with SQL."],
    )

    mock_llm = MagicMock()
    mock_llm.with_structured_output.side_effect = lambda schema: (
        parsed_mock if schema is ParsedRequest else (plan_mock if schema is SearchPlanOutput else report_mock)
    )

    sample_jobs = [
        {
            "id": f"j{i}",
            "title": "Data Analyst",
            "company": f"Co {i}",
            "location": "Bangalore",
            "description": "SQL and Python",
            "salary_min": 1000000,
            "salary_max": 1400000,
        }
        for i in range(20)
    ]
    mock_tool = MagicMock()
    mock_tool.invoke.return_value = {"jobs": sample_jobs, "errors": []}

    with patch("agent.nodes._get_llm", return_value=mock_llm), patch("agent.nodes.fetch_adzuna_jobs", mock_tool):
        graph = build_graph()
        result = graph.invoke(
            _make_initial_state("Data Analyst, Bangalore, Mid-level, Full-time, INR"),
            config={"configurable": {"thread_id": "test-clear"}},
        )

    assert "__interrupt__" not in result
    assert result["final_report"]["run_notes"]["clarification_asked"] is False
    assert result["final_report"]["demand_total_postings"] == 20
    assert result["final_report_markdown"]


def test_ambiguous_request_pause_resume_and_max_two_retries():
    parsed_mock = MagicMock()
    parsed_mock.invoke.side_effect = [
        ParsedRequest(
            role=None,
            location=None,
            clarification_needed=True,
            clarification_questions=[
                "What specific engineering role are you hiring for?",
                "Which city are you targeting?",
            ],
        ),
        ParsedRequest(
            role="Software Engineer",
            location="Austin, Texas",
            experience="Senior",
            currency="USD",
            clarification_needed=False,
        ),
    ]
    plan_mock = MagicMock()
    plan_mock.invoke.return_value = SearchPlanOutput(
        title_variations=["Software Engineer", "Backend Engineer", "Developer"],
        broadened_location="Texas",
        rationale="Broaden from Austin to Texas on retry.",
    )
    report_mock = MagicMock()
    report_mock.invoke.return_value = ReportNarrativeOutput(
        hiring_outlook="Hard to fill",
        summary="Few postings found.",
        insights=[
            MarketInsight(
                title="Limited volume",
                detail="Only 1 posting matched.",
                confidence="Low",
                evidence_count=1,
            )
        ],
        recommendations=["Broaden search criteria."],
    )

    mock_llm = MagicMock()
    mock_llm.with_structured_output.side_effect = lambda schema: (
        parsed_mock if schema is ParsedRequest else (plan_mock if schema is SearchPlanOutput else report_mock)
    )

    mock_tool = MagicMock()
    mock_tool.invoke.return_value = {
        "jobs": [{"id": "s1", "title": "Software Engineer", "company": "Acme", "location": "Austin", "description": "Python"}],
        "errors": [],
    }

    with patch("agent.nodes._get_llm", return_value=mock_llm), patch("agent.nodes.fetch_adzuna_jobs", mock_tool):
        graph = build_graph()
        cfg = {"configurable": {"thread_id": "test-ambig"}}

        paused = graph.invoke(_make_initial_state("Engineer, Texas"), config=cfg)
        assert "__interrupt__" in paused
        questions = paused["__interrupt__"][0].value["questions"]
        assert 1 <= len(questions) <= 3

        resumed = graph.invoke(Command(resume="Software Engineer, Austin, Senior"), config=cfg)

    assert "__interrupt__" not in resumed
    assert resumed["final_report"]["run_notes"]["clarification_asked"] is True
    assert resumed["retry_count"] == 2
    assert resumed["final_report"]["run_notes"]["retries_used"] == 2
    assert resumed["final_report_markdown"]
