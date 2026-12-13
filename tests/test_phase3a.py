"""Phase 3A tests: model-bound tool calling (bind_tools + ToolNode) and guards."""

import json
import os
from unittest.mock import MagicMock, patch

import pytest
import requests
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from agent.graph import build_graph
from agent.nodes import MAX_TOOL_CALL_ITERATIONS, fetch_agent_node, route_after_fetch_agent
from schemas.report import (
    MarketInsight,
    ParsedRequest,
    ReportNarrativeOutput,
    SearchPlanOutput,
)
from tools.jobs_api import AdzunaSearchInput, fetch_adzuna_jobs


def _base_state(user_request: str) -> dict:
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
        "clarification_attempts": 0,
        "clarification_stopped_early": False,
        "search_plan": [],
        "messages": [],
        "tool_call_count": 0,
        "postings": [],
        "retry_count": 0,
        "analysis": None,
        "final_report": None,
        "final_report_markdown": None,
        "errors": [],
    }


def test_tool_registration_and_pydantic_args_schema():
    assert fetch_adzuna_jobs.args_schema is AdzunaSearchInput
    assert "ADZUNA_APP_ID" not in AdzunaSearchInput.model_fields
    assert "ADZUNA_APP_KEY" not in AdzunaSearchInput.model_fields

    graph = build_graph()
    assert "tools" in graph.get_graph().nodes
    assert "fetch_agent" in graph.get_graph().nodes


def test_gemini_tool_binding_and_requesting_tool():
    mock_bound = MagicMock()
    mock_bound.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_1",
                "name": "fetch_adzuna_jobs",
                "args": {"job_title": "Data Analyst", "location": "Bangalore"},
            }
        ],
    )
    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_bound

    state = _base_state("Data Analyst in Bangalore")
    state["search_plan"] = [{"job_title": "Data Analyst", "location": "Bangalore"}]

    with patch("agent.nodes._get_llm", return_value=mock_llm):
        out = fetch_agent_node(state)

    mock_llm.bind_tools.assert_called_once_with([fetch_adzuna_jobs])
    assert out["tool_call_count"] == 1
    assert len(out["messages"][0].tool_calls) == 1
    assert route_after_fetch_agent({**state, **out}) == "tools"


def test_gemini_responds_without_tool_and_does_not_loop():
    mock_bound = MagicMock()
    mock_bound.invoke.return_value = AIMessage(content="No tool call needed.", tool_calls=[])
    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_bound

    state = _base_state("Data Analyst in Bangalore")
    state["search_plan"] = [{"job_title": "Data Analyst", "location": "Bangalore"}]

    with patch("agent.nodes._get_llm", return_value=mock_llm):
        out = fetch_agent_node(state)

    assert route_after_fetch_agent({**state, **out}) == "collect_results"


def test_invalid_tool_arguments_and_max_tool_execution_guard():
    # Invalid args (max_pages=99 exceeds schema le=10)
    mock_bound = MagicMock()
    mock_bound.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "bad_call",
                "name": "fetch_adzuna_jobs",
                "args": {"job_title": "Data Analyst", "max_pages": 99},
            }
        ],
    )
    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_bound

    state = _base_state("Data Analyst in Bangalore")
    with patch("agent.nodes._get_llm", return_value=mock_llm):
        out = fetch_agent_node(state)
    assert any("Invalid tool arguments" in e for e in out["errors"])
    assert route_after_fetch_agent({**state, **out}) == "collect_results"

    # Max tool execution guard
    mock_bound.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {"id": "c_guard", "name": "fetch_adzuna_jobs", "args": {"job_title": "Data Analyst"}}
        ],
    )
    state["tool_call_count"] = MAX_TOOL_CALL_ITERATIONS
    with patch("agent.nodes._get_llm", return_value=mock_llm):
        out_guard = fetch_agent_node(state)
    assert any("maximum tool execution guard" in e.lower() for e in out_guard["errors"])
    assert route_after_fetch_agent({**state, **out_guard}) == "collect_results"


def test_toolnode_execution_tool_result_returned_to_gemini_and_api_failure():
    # 1. ToolNode executes fetch_adzuna_jobs -> returns ToolMessage -> Gemini interprets it
    parsed_mock = MagicMock()
    parsed_mock.invoke.return_value = ParsedRequest(
        role="Data Analyst", location="Bangalore", currency="INR", clarification_needed=False
    )
    plan_mock = MagicMock()
    plan_mock.invoke.return_value = SearchPlanOutput(
        title_variations=["Data Analyst"], broadened_location="India"
    )
    report_mock = MagicMock()
    report_mock.invoke.return_value = ReportNarrativeOutput(
        hiring_outlook="Competitive",
        hiring_outlook_reason="20 postings retrieved.",
        summary="Summary.",
        insights=[MarketInsight(title="SQL", detail="High demand", confidence="High", evidence_count=20)],
        recommendations=["Lead with SQL."],
    )

    bound_mock = MagicMock()
    bound_mock.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_ok",
                    "name": "fetch_adzuna_jobs",
                    "args": {"job_title": "Data Analyst", "location": "Bangalore", "max_pages": 1, "results_per_page": 20},
                }
            ],
        ),
        AIMessage(content="Retrieved 20 Data Analyst postings.", tool_calls=[]),
    ]

    mock_llm = MagicMock()
    mock_llm.with_structured_output.side_effect = lambda s: (
        parsed_mock if s is ParsedRequest else (plan_mock if s is SearchPlanOutput else report_mock)
    )
    mock_llm.bind_tools.return_value = bound_mock

    adzuna_resp = MagicMock()
    adzuna_resp.raise_for_status.return_value = None
    adzuna_resp.json.return_value = {
        "count": 20,
        "results": [
            {"id": f"a{i}", "title": "Data Analyst", "company": {"display_name": f"Co {i}"}, "location": {"display_name": "Bangalore"}, "description": "SQL"}
            for i in range(20)
        ],
    }

    with patch("agent.nodes._get_llm", return_value=mock_llm), \
         patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}), \
         patch("tools.jobs_api.requests.get", return_value=adzuna_resp):
        graph = build_graph()
        res = graph.invoke(
            _base_state("Data Analyst, Bangalore, INR"),
            config={"configurable": {"thread_id": "p3a-clear-toolnode"}},
        )

    # Verify ToolMessage was returned to Gemini on the second bound_mock.invoke call
    second_call_messages = bound_mock.invoke.call_args_list[1][0][0]
    assert any(isinstance(m, ToolMessage) for m in second_call_messages)
    assert res["final_report"]["demand_total_postings"] == 20

    # 2. Adzuna HTTP 401 failure handled gracefully inside ToolNode (zero fabricated jobs)
    bound_err = MagicMock()
    bound_err.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{"id": "call_401", "name": "fetch_adzuna_jobs", "args": {"job_title": "Data Analyst", "location": "Bangalore"}}],
        ),
        AIMessage(content="API auth failed.", tool_calls=[]),
        AIMessage(content="Retry 1.", tool_calls=[]),
        AIMessage(content="Retry 2.", tool_calls=[]),
    ]
    mock_llm.bind_tools.return_value = bound_err

    http_401_resp = MagicMock()
    http_401_resp.status_code = 401
    http_401_err = requests.exceptions.HTTPError(response=http_401_resp)
    http_401_resp.raise_for_status.side_effect = http_401_err

    with patch("agent.nodes._get_llm", return_value=mock_llm), \
         patch.dict(os.environ, {"ADZUNA_APP_ID": "bad", "ADZUNA_APP_KEY": "bad"}), \
         patch("tools.jobs_api.requests.get", return_value=http_401_resp):
        graph = build_graph()
        res_err = graph.invoke(
            _base_state("Data Analyst, Bangalore"),
            config={"configurable": {"thread_id": "p3a-401"}},
        )

    assert res_err["final_report"]["demand_total_postings"] == 0
    assert any("authentication failed" in e.lower() for e in res_err["final_report"]["run_notes"]["errors"])


def test_human_clarification_before_tool_execution_ambiguous_workflow():
    parsed_mock = MagicMock()
    parsed_mock.invoke.side_effect = [
        ParsedRequest(role=None, location=None, clarification_needed=True, clarification_questions=["Which role and city?"]),
        ParsedRequest(role="Software Engineer", location="Austin, Texas", currency="USD", clarification_needed=False),
    ]
    plan_mock = MagicMock()
    plan_mock.invoke.return_value = SearchPlanOutput(
        title_variations=["Software Engineer"], broadened_location="Texas"
    )
    report_mock = MagicMock()
    report_mock.invoke.return_value = ReportNarrativeOutput(
        hiring_outlook="Competitive",
        hiring_outlook_reason="20 Austin postings.",
        summary="Summary.",
        insights=[MarketInsight(title="Java", detail="Java in demand", confidence="High", evidence_count=20)],
        recommendations=["Lead with Java."],
    )
    bound_mock = MagicMock()
    bound_mock.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{"id": "c_ambig", "name": "fetch_adzuna_jobs", "args": {"job_title": "Software Engineer", "location": "Austin, Texas", "max_pages": 1, "results_per_page": 20}}],
        ),
        AIMessage(content="Fetched 20 postings.", tool_calls=[]),
    ]

    mock_llm = MagicMock()
    mock_llm.with_structured_output.side_effect = lambda s: (
        parsed_mock if s is ParsedRequest else (plan_mock if s is SearchPlanOutput else report_mock)
    )
    mock_llm.bind_tools.return_value = bound_mock

    adzuna_resp = MagicMock()
    adzuna_resp.raise_for_status.return_value = None
    adzuna_resp.json.return_value = {
        "count": 20,
        "results": [
            {"id": f"tx{i}", "title": "Software Engineer", "company": {"display_name": f"TxCo {i}"}, "location": {"display_name": "Austin"}, "description": "Java"}
            for i in range(20)
        ],
    }

    with patch("agent.nodes._get_llm", return_value=mock_llm), \
         patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}), \
         patch("tools.jobs_api.requests.get", return_value=adzuna_resp):
        graph = build_graph()
        cfg = {"configurable": {"thread_id": "p3a-ambig"}}

        paused = graph.invoke(_base_state("Engineer, Texas"), config=cfg)
        assert "__interrupt__" in paused
        # Adzuna / bind_tools MUST NOT be called before human clarification
        assert bound_mock.invoke.call_count == 0

        resumed = graph.invoke(Command(resume="Software Engineer, Austin, Senior"), config=cfg)

    assert "__interrupt__" not in resumed
    assert bound_mock.invoke.call_count == 2
    assert resumed["final_report"]["run_notes"]["clarification_asked"] is True
    assert resumed["final_report"]["demand_total_postings"] == 20


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Optional live Gemini + Adzuna tool-calling test; set RUN_LIVE_TESTS=1 to execute.",
)
def test_live_gemini_tool_calling_optional():
    graph = build_graph()
    res = graph.invoke(
        _base_state("Data Analyst, Bangalore, Mid-level, Full-time, INR"),
        config={"configurable": {"thread_id": "live-p3a-check"}},
    )
    assert res["final_report"]["demand_total_postings"] > 0
