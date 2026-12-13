"""Regression tests for Indian city mappings, country selector, retry tool calls, and UI errors."""

import os
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage
from langgraph.types import Command

from agent.graph import build_graph
from schemas.report import (
    BatchSkillExtractionOutput,
    MarketInsight,
    ParsedRequest,
    ReportNarrativeOutput,
    SearchPlanOutput,
)
from tools.jobs_api import SUPPORTED_COUNTRIES, infer_country_code


def _base_state(user_request: str, country: str = "in", **overrides) -> dict:
    state = {
        "user_request": user_request,
        "recruiter_id": "rec_fix",
        "memory_enabled": False,
        "applied_preferences": {},
        "role": None,
        "location": None,
        "country": country,
        "experience": None,
        "work_type": None,
        "currency": None,
        "clarification_needed": False,
        "clarification_questions": [],
        "clarification_answers": [],
        "clarification_attempts": 0,
        "clarification_stopped_early": False,
        "require_plan_approval": False,
        "search_plan": [],
        "plan_summary": None,
        "plan_approval_status": "pending",
        "plan_revisions": 0,
        "plan_validation_error": None,
        "messages": [],
        "attempt_msg_start": 0,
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


def test_indian_city_mappings_and_existing_countries():
    for city in (
        "Noida",
        "Greater Noida",
        "Gurgaon",
        "Gurugram",
        "Kolkata",
        "Ahmedabad",
        "Jaipur",
        "Kochi",
        "Indore",
        "Chandigarh",
        "Mohali",
    ):
        assert infer_country_code(city) == "in", f"Expected 'in' for {city}"

    assert infer_country_code("New York") == "us"
    assert infer_country_code("London") == "gb"
    assert infer_country_code("Toronto") == "ca"
    assert infer_country_code("Sydney") == "au"
    assert infer_country_code("Berlin") == "de"
    assert infer_country_code("Singapore") == "sg"
    assert "in" in SUPPORTED_COUNTRIES and SUPPORTED_COUNTRIES["in"] == "India"


def test_explicit_country_precedence_and_where_parameter():
    cases = [
        ("in", "Mohali"),
        ("in", "Jaipur"),
        ("in", "Noida"),
        ("us", "New York"),
        ("gb", "London"),
    ]
    for expected_country, city in cases:
        assert infer_country_code(city, explicit_country=expected_country) == expected_country

    # Explicit country overrides location-based inference
    assert infer_country_code("London", explicit_country="us") == "us"


def test_country_preserved_across_clarification_approval_and_fresh_tool_retries():
    parsed_mock = MagicMock()
    parsed_mock.invoke.side_effect = [
        ParsedRequest(role=None, location=None, clarification_needed=True, clarification_questions=["Which role and city?"]),
        ParsedRequest(role="Software Engineer", location="Noida", currency="INR", clarification_needed=False),
    ]
    plan_mock = MagicMock()
    plan_mock.invoke.return_value = SearchPlanOutput(
        title_variations=["Software Engineer", "Backend Engineer", "Developer"],
        broadened_location="India",
        rationale="Search Noida, broaden on retry.",
    )
    batch_mock = MagicMock()
    batch_mock.invoke.return_value = BatchSkillExtractionOutput(items=[])
    report_mock = MagicMock()
    report_mock.invoke.return_value = ReportNarrativeOutput(
        hiring_outlook="Competitive",
        hiring_outlook_reason="3 postings retrieved after 2 retries.",
        summary="Summary.",
        insights=[MarketInsight(title="Python", detail="Python requested.", confidence="Low", evidence_count=3)],
        recommendations=["Lead with Python."],
    )

    # Attempt 0 + Retry 1 + Retry 2: each attempt gets a clean message window and calls tool fresh!
    bound_mock = MagicMock()
    bound_mock.invoke.side_effect = [
        AIMessage(content="", tool_calls=[{"id": "t0", "name": "fetch_adzuna_jobs", "args": {"job_title": "Software Engineer", "location": "Noida"}}]),
        AIMessage(content="Attempt 0 got 1 job.", tool_calls=[]),
        AIMessage(content="", tool_calls=[{"id": "t1", "name": "fetch_adzuna_jobs", "args": {"job_title": "Backend Engineer", "location": "Noida"}}]),
        AIMessage(content="Retry 1 got 1 job.", tool_calls=[]),
        AIMessage(content="", tool_calls=[{"id": "t2", "name": "fetch_adzuna_jobs", "args": {"job_title": "Developer", "location": "India"}}]),
        AIMessage(content="Retry 2 got 1 job.", tool_calls=[]),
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

    resp0 = MagicMock()
    resp0.raise_for_status.return_value = None
    resp0.json.return_value = {"count": 1, "results": [{"id": "n0", "title": "SWE", "company": {"display_name": "A"}, "location": {"display_name": "Noida"}, "description": "Python"}]}

    resp1 = MagicMock()
    resp1.raise_for_status.return_value = None
    resp1.json.return_value = {"count": 1, "results": [{"id": "n1", "title": "BE", "company": {"display_name": "B"}, "location": {"display_name": "Noida"}, "description": "Python"}]}

    resp2 = MagicMock()
    resp2.raise_for_status.return_value = None
    resp2.json.return_value = {"count": 1, "results": [{"id": "n2", "title": "Dev", "company": {"display_name": "C"}, "location": {"display_name": "India"}, "description": "Python"}]}

    with patch("agent.nodes._get_llm", return_value=mock_llm), \
         patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}), \
         patch("tools.jobs_api.requests.get", side_effect=[resp0, resp1, resp2]) as mock_get:
        graph = build_graph()
        cfg = {"configurable": {"thread_id": "test-retries-noida"}}

        p1 = graph.invoke(_base_state("Engineer", country="in", require_plan_approval=True), config=cfg)
        assert "__interrupt__" in p1

        p2 = graph.invoke(Command(resume="Software Engineer in Noida"), config=cfg)
        assert p2["__interrupt__"][0].value["type"] == "plan_approval"
        assert p2["__interrupt__"][0].value["plan_summary"]["country"] == "in"

        res = graph.invoke(Command(resume={"action": "approve"}), config=cfg)

    # All 3 attempts (initial + 2 retries) executed fresh Adzuna calls on the /in/ endpoint!
    assert mock_get.call_count == 3
    for call in mock_get.call_args_list:
        assert "/in/search/" in call[0][0]
    assert mock_get.call_args_list[0][1]["params"]["where"] == "Noida"
    assert res["retry_count"] == 2
    assert res["final_report"]["demand_total_postings"] == 3
    assert len(res["messages"]) >= 6


def test_dashboard_displays_api_errors_without_secrets():
    import app

    fake_state_result = {
        "final_report": {
            "role": "Software Engineer",
            "location": "Noida",
            "hiring_outlook": "Hard to fill",
            "hiring_outlook_reason": "API rate limit reached.",
            "summary": "No jobs fetched.",
            "demand_total_postings": 0,
            "salary": {"currency": "INR", "salary_disclosure_pct": 0.0, "disclosed_count": 0, "missing_salary_count": 0},
            "top_skills": [],
            "top_companies": [],
            "insights": [],
            "recommendations": [],
            "run_notes": {"errors": ["Adzuna API rate limit reached on page 1."]},
        },
        "final_report_markdown": "# Report",
    }

    def _fake_columns(spec):
        count = spec if isinstance(spec, int) else len(spec)
        return [MagicMock() for _ in range(count)]

    with patch.object(app.st, "warning") as mock_warn, \
         patch.object(app.st, "markdown"), \
         patch.object(app.st, "columns", side_effect=_fake_columns), \
         patch.object(app.st, "download_button"), \
         patch.object(app.st, "tabs", return_value=[MagicMock(), MagicMock(), MagicMock(), MagicMock()]):
        app._render_report(fake_state_result)

    warn_calls = [str(c.args[0]) for c in mock_warn.call_args_list]
    assert any("Adzuna API rate limit reached" in w for w in warn_calls)


def test_unknown_country_without_explicit_selection_returns_validation_error():
    from tools.jobs_api import fetch_adzuna_jobs

    with patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}):
        res = fetch_adzuna_jobs.invoke({"job_title": "Software Engineer", "location": "Remote", "country": ""})

    assert res["jobs"] == []
    assert res["country"] == ""
    assert len(res["errors"]) == 1
    assert "Country could not be determined" in res["errors"][0]


def test_mandatory_input_validation_ui_and_backend_and_optional_fields():
    import pytest
    import app
    from agent.nodes import parse_and_check_node, validate_mandatory_inputs

    # All 6 mandatory fields missing -> 6 errors
    errs = app.validate_search_inputs("", "", "", "Select experience level...", "Select employment type...", "")
    assert set(errs.keys()) == {"role", "country", "location", "experience", "work_type", "currency"}

    # Missing single fields individually
    assert "role" in app.validate_search_inputs("   ", "in", "Noida", "Mid-level", "Full-time", "INR")
    assert "country" in app.validate_search_inputs("SWE", "", "Noida", "Mid-level", "Full-time", "INR")
    assert "location" in app.validate_search_inputs("SWE", "in", "  ", "Mid-level", "Full-time", "INR")
    assert "experience" in app.validate_search_inputs("SWE", "in", "Noida", "Select experience level...", "Full-time", "INR")
    assert "work_type" in app.validate_search_inputs("SWE", "in", "Noida", "Mid-level", "Select employment type...", "INR")

    # Valid with optional Scout Skills and Additional Context empty
    ok_errs = app.validate_search_inputs("Software Engineer", "in", "Noida", "Mid-level", "Full-time", "INR")
    assert ok_errs == {}

    # Backend strict_validation prevents execution if UI bypassed
    bad_state = _base_state("test", strict_validation=True, role="", country="in", location="Noida", experience="Mid-level", work_type="Full-time", currency="INR")
    assert len(validate_mandatory_inputs(bad_state)) == 1
    with pytest.raises(ValueError, match="Mandatory input validation failed"):
        parse_and_check_node(bad_state)


def test_default_inr_and_alternative_currency_preserved_across_cycles():
    import app

    # Default state from _build_initial_state with empty optional fields
    init_inr = app._build_initial_state("Software Engineer", "Noida", "in", "Mid-level", "Full-time", "INR", "", "")
    assert init_inr["country"] == "in"
    assert init_inr["currency"] == "INR"
    assert init_inr["strict_validation"] is True

    # Alternative currency (USD) preserved across clarification, approval, and retries
    parsed_mock = MagicMock()
    parsed_mock.invoke.side_effect = [
        ParsedRequest(role=None, location=None, clarification_needed=True, clarification_questions=["Which city?"]),
        ParsedRequest(role="Software Engineer", location="New York", currency="USD", clarification_needed=False),
    ]
    plan_mock = MagicMock()
    plan_mock.invoke.return_value = SearchPlanOutput(title_variations=["Software Engineer"], broadened_location="USA")
    batch_mock = MagicMock()
    batch_mock.invoke.return_value = BatchSkillExtractionOutput(items=[])
    report_mock = MagicMock()
    report_mock.invoke.return_value = ReportNarrativeOutput(
        hiring_outlook="Competitive",
        hiring_outlook_reason="1 posting.",
        summary="Summary.",
        insights=[MarketInsight(title="Python", detail="Python.", confidence="Low", evidence_count=1)],
        recommendations=["Lead with Python."],
    )
    bound_mock = MagicMock()
    bound_mock.invoke.side_effect = [
        AIMessage(content="", tool_calls=[{"id": "u0", "name": "fetch_adzuna_jobs", "args": {"job_title": "Software Engineer", "location": "New York"}}]),
        AIMessage(content="Got 1.", tool_calls=[]),
        AIMessage(content="", tool_calls=[{"id": "u1", "name": "fetch_adzuna_jobs", "args": {"job_title": "Software Engineer", "location": "New York"}}]),
        AIMessage(content="Got 0.", tool_calls=[]),
        AIMessage(content="", tool_calls=[{"id": "u2", "name": "fetch_adzuna_jobs", "args": {"job_title": "Software Engineer", "location": "USA"}}]),
        AIMessage(content="Got 0.", tool_calls=[]),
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

    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"count": 1, "results": [{"id": "us1", "title": "SWE", "company": {"display_name": "X"}, "location": {"display_name": "New York"}, "description": "Python", "salary_min": 150000, "salary_max": 170000}]}

    with patch("agent.nodes._get_llm", return_value=mock_llm), \
         patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}), \
         patch("tools.jobs_api.requests.get", return_value=resp):
        graph = build_graph()
        cfg = {"configurable": {"thread_id": "test-usd-cycles"}}
        graph.invoke(_base_state("SWE", country="us", currency="USD", require_plan_approval=True), config=cfg)
        graph.invoke(Command(resume="New York"), config=cfg)
        res = graph.invoke(Command(resume={"action": "approve"}), config=cfg)

    assert res["final_report"]["salary"]["currency"] == "USD"
    assert res["country"] == "us"


def test_independent_error_clearing_and_one_shot_scroll_flag():
    import app

    # 1. Empty role & location -> both show errors
    errs1 = app.validate_search_inputs("", "in", "", "Mid-level", "Full-time", "INR")
    assert "role" in errs1 and "location" in errs1

    # 2. Fill role only -> role error disappears, location error stays
    errs2 = app.validate_search_inputs("Software Engineer", "in", "", "Mid-level", "Full-time", "INR")
    assert "role" not in errs2 and "location" in errs2

    # 3. Clear role again -> role error returns
    errs3 = app.validate_search_inputs("   ", "in", "", "Mid-level", "Full-time", "INR")
    assert "role" in errs3 and "location" in errs3

    # 4. One-shot scroll_to_approval flag set only on plan_approval interrupt
    app.st.session_state.clear()
    app._init_session_state()
    assert app.st.session_state.scroll_to_approval is False

    app._handle_graph_output(
        {"__interrupt__": [MagicMock(value={"type": "plan_approval", "plan_summary": {"original_job_title": "SWE"}})]}
    )
    assert app.st.session_state.scroll_to_approval is True

    app._handle_graph_output({"final_report": {"role": "SWE"}, "final_report_markdown": "# OK"})
    assert app.st.session_state.scroll_to_approval is False
