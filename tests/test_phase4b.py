"""Phase 4B tests: second human-in-the-loop approval pause, edit, reject, and guards."""

import os
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage
from langgraph.types import Command

from agent.graph import build_graph
from agent.memory_store import create_store, get_recruiter_preferences
from schemas.report import (
    BatchSkillExtractionOutput,
    MarketInsight,
    ParsedRequest,
    ReportNarrativeOutput,
    SearchPlanOutput,
)


def _base_state(user_request: str, **overrides) -> dict:
    state = {
        "user_request": user_request,
        "recruiter_id": "rec_4b",
        "memory_enabled": True,
        "applied_preferences": {},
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
        "require_plan_approval": True,
        "search_plan": [],
        "plan_summary": None,
        "plan_approval_status": "pending",
        "plan_revisions": 0,
        "plan_validation_error": None,
        "messages": [],
        "tool_call_count": 0,
        "postings": [],
        "retry_count": 0,
        "batch_results": [],
        "analysis": None,
        "final_report": None,
        "final_report_markdown": None,
        "errors": [],
    }
    state.update(overrides)
    return state


def _make_mocks(parsed_side_effect, bound_side_effect=None):
    parsed_mock = MagicMock()
    parsed_mock.invoke.side_effect = parsed_side_effect
    plan_mock = MagicMock()
    plan_mock.invoke.return_value = SearchPlanOutput(
        title_variations=["Data Analyst", "BI Analyst"],
        broadened_location="India",
        rationale="Targeted Data Analyst search.",
    )
    batch_mock = MagicMock()
    batch_mock.invoke.return_value = BatchSkillExtractionOutput(items=[])
    report_mock = MagicMock()
    report_mock.invoke.return_value = ReportNarrativeOutput(
        hiring_outlook="Competitive",
        hiring_outlook_reason="20 postings retrieved.",
        summary="Summary.",
        insights=[MarketInsight(title="SQL", detail="High demand", confidence="High", evidence_count=20)],
        recommendations=["Lead with SQL."],
    )
    bound_mock = MagicMock()
    if bound_side_effect is not None:
        bound_mock.invoke.side_effect = bound_side_effect
    else:
        bound_mock.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "fetch_adzuna_jobs", "args": {"job_title": "Data Analyst", "location": "Bangalore"}}],
            ),
            AIMessage(content="Fetched 20 postings.", tool_calls=[]),
        ]

    mock_llm = MagicMock()
    mock_llm.with_structured_output.side_effect = lambda s: (
        parsed_mock if s is ParsedRequest else (
            plan_mock if s is SearchPlanOutput else (
                batch_mock if s is BatchSkillExtractionOutput else report_mock
            )
        )
    )
    mock_llm.bind_tools.return_value = bound_mock
    return mock_llm, bound_mock


def _adzuna_ok():
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {
        "count": 20,
        "results": [
            {"id": f"b{i}", "title": "Data Analyst", "company": {"display_name": f"Co {i}"}, "location": {"display_name": "Bangalore"}, "description": "SQL"}
            for i in range(20)
        ],
    }
    return resp


def test_clear_request_pauses_for_plan_approval_then_fetches_on_approve():
    mock_llm, bound_mock = _make_mocks(
        [ParsedRequest(role="Data Analyst", location="Bangalore", currency="INR", clarification_needed=False)]
    )

    with patch("agent.nodes._get_llm", return_value=mock_llm), \
         patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}), \
         patch("tools.jobs_api.requests.get", return_value=_adzuna_ok()) as mock_get:
        graph = build_graph()
        cfg = {"configurable": {"thread_id": "p4b-approve"}}

        paused = graph.invoke(_base_state("Data Analyst in Bangalore, INR"), config=cfg)
        assert "__interrupt__" in paused
        payload = paused["__interrupt__"][0].value
        assert payload["type"] == "plan_approval"
        assert payload["plan_summary"]["original_job_title"] == "Data Analyst"
        # No Adzuna or tool calls before approval!
        assert bound_mock.invoke.call_count == 0
        assert mock_get.call_count == 0

        res = graph.invoke(Command(resume={"action": "approve"}), config=cfg)

    assert "__interrupt__" not in res
    assert res["plan_approval_status"] == "approved"
    assert mock_get.call_count == 1
    assert res["final_report"]["demand_total_postings"] == 20


def test_ambiguous_request_clarifies_then_plan_approval_then_fetch():
    mock_llm, bound_mock = _make_mocks(
        [
            ParsedRequest(role=None, location=None, clarification_needed=True, clarification_questions=["Which role and city?"]),
            ParsedRequest(role="Software Engineer", location="Austin, Texas", currency="USD", clarification_needed=False),
        ]
    )

    with patch("agent.nodes._get_llm", return_value=mock_llm), \
         patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}), \
         patch("tools.jobs_api.requests.get", return_value=_adzuna_ok()) as mock_get:
        graph = build_graph()
        cfg = {"configurable": {"thread_id": "p4b-ambig"}}

        p1 = graph.invoke(_base_state("Engineer, Texas"), config=cfg)
        assert "questions" in p1["__interrupt__"][0].value
        assert mock_get.call_count == 0

        p2 = graph.invoke(Command(resume="Software Engineer, Austin, Senior"), config=cfg)
        assert p2["__interrupt__"][0].value["type"] == "plan_approval"
        assert mock_get.call_count == 0

        res = graph.invoke(Command(resume={"action": "approve"}), config=cfg)

    assert res["final_report"]["run_notes"]["clarification_asked"] is True
    assert mock_get.call_count == 1


def test_edit_search_plan_invalid_edit_and_temporary_store_isolation():
    store = create_store()
    mock_llm, bound_mock = _make_mocks(
        [ParsedRequest(role="Data Analyst", location="Bangalore", currency="INR", clarification_needed=False)],
        bound_side_effect=[
            AIMessage(
                content="",
                tool_calls=[{"id": "c_ed", "name": "fetch_adzuna_jobs", "args": {"job_title": "Analytics Engineer", "location": "Mumbai"}}],
            ),
            AIMessage(content="Done.", tool_calls=[]),
        ],
    )

    with patch("agent.nodes._get_llm", return_value=mock_llm), \
         patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}), \
         patch("tools.jobs_api.requests.get", return_value=_adzuna_ok()) as mock_get:
        graph = build_graph(store=store)
        cfg = {"configurable": {"thread_id": "p4b-edit"}}

        paused = graph.invoke(_base_state("Data Analyst in Bangalore, INR"), config=cfg)
        assert paused["__interrupt__"][0].value["type"] == "plan_approval"

        # Invalid edit (empty location) -> validation error, stays on approve_plan, 0 Adzuna calls
        invalid_res = graph.invoke(
            Command(resume={"action": "edit", "edits": {"title_variations": "Analytics Engineer", "location": ""}}),
            config=cfg,
        )
        assert "__interrupt__" in invalid_res
        assert invalid_res["__interrupt__"][0].value["validation_error"] is not None
        assert mock_get.call_count == 0

        # Valid edit -> updates plan, increments revisions to 1, requires approval again
        edited_res = graph.invoke(
            Command(resume={"action": "edit", "edits": {"title_variations": "Analytics Engineer", "location": "Mumbai", "currency": "USD"}}),
            config=cfg,
        )
        assert "__interrupt__" in edited_res
        payload = edited_res["__interrupt__"][0].value
        assert payload["revisions"] == 1
        assert payload["plan_summary"]["location"] == "Mumbai"
        assert mock_get.call_count == 0

        # Approve updated plan -> executes Adzuna once with Mumbai!
        final = graph.invoke(Command(resume={"action": "approve"}), config=cfg)

    assert mock_get.call_count == 1
    assert mock_get.call_args[1]["params"]["where"] == "Mumbai"
    assert final["final_report"]["location"] == "Mumbai"
    # Temporary search-plan edit (Mumbai, USD) must NOT overwrite Store (Bangalore, INR)
    saved = get_recruiter_preferences(store, "rec_4b")
    assert saved["default_location"] == "Bangalore"
    assert saved["preferred_currency"] == "INR"


def test_reject_search_plan_and_max_revisions_guard():
    mock_llm, _ = _make_mocks(
        [ParsedRequest(role="Data Analyst", location="Bangalore", clarification_needed=False)]
    )

    with patch("agent.nodes._get_llm", return_value=mock_llm), \
         patch("tools.jobs_api.requests.get") as mock_get:
        graph = build_graph()

        # 1. Explicit rejection
        cfg_rej = {"configurable": {"thread_id": "p4b-reject"}}
        graph.invoke(_base_state("Data Analyst in Bangalore"), config=cfg_rej)
        rej = graph.invoke(Command(resume={"action": "reject"}), config=cfg_rej)
        assert "__interrupt__" not in rej
        assert rej["plan_approval_status"] == "rejected"
        assert rej["final_report"]["demand_total_postings"] == 0
        assert mock_get.call_count == 0

    # 2. Maximum 3 revisions guard
    mock_llm2, _ = _make_mocks(
        [ParsedRequest(role="Data Analyst", location="Bangalore", clarification_needed=False)]
    )
    with patch("agent.nodes._get_llm", return_value=mock_llm2), \
         patch("tools.jobs_api.requests.get") as mock_get2:
        graph2 = build_graph()
        cfg_max = {"configurable": {"thread_id": "p4b-max-rev"}}
        graph2.invoke(_base_state("Data Analyst in Bangalore"), config=cfg_max)
        for i in range(3):
            p = graph2.invoke(
                Command(resume={"action": "edit", "edits": {"title_variations": f"Role {i}", "location": "Delhi"}}),
                config=cfg_max,
            )
            assert p["__interrupt__"][0].value["revisions"] == i + 1

        # 4th edit exceeds MAX_PLAN_REVISIONS (3) -> stops gracefully
        stopped = graph2.invoke(
            Command(resume={"action": "edit", "edits": {"title_variations": "Role 4", "location": "Pune"}}),
            config=cfg_max,
        )
        assert "__interrupt__" not in stopped
        assert stopped["plan_approval_status"] == "rejected"
        assert mock_get2.call_count == 0
