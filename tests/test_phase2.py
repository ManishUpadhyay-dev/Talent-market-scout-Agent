"""Phase 2 tests: salary normalization, posting recency, outlook reason, structured recs, clarification guard."""

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from langgraph.types import Command

from agent.graph import build_graph
from analysis.market_analysis import compute_recency_metrics, compute_salary_metrics
from schemas.report import (
    MarketInsight,
    ParsedRequest,
    RecencySummary,
    ReportNarrativeOutput,
    RunNotes,
    SalarySummary,
    SearchPlanOutput,
    StructuredRecommendation,
    TalentMarketReport,
    report_to_json,
    report_to_markdown,
)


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
        "postings": [],
        "retry_count": 0,
        "analysis": None,
        "final_report": None,
        "final_report_markdown": None,
        "errors": [],
    }


# --- 1. SALARY NORMALIZATION TESTS ---

def test_salary_hourly_daily_weekly_monthly_annual():
    hourly = compute_salary_metrics([{"salary_min": 50, "salary_max": 50, "salary_period": "hourly"}])
    assert hourly["median_salary"] == 50 * 2080
    assert hourly["records_used_count"] == 1
    assert any("2,080" in n for n in hourly["conversion_notes"])

    daily = compute_salary_metrics([{"salary_min": 400, "salary_max": 400, "salary_period": "daily"}])
    assert daily["median_salary"] == 400 * 260
    assert any("260" in n for n in daily["conversion_notes"])

    weekly = compute_salary_metrics([{"salary_min": 2000, "salary_max": 2000, "salary_period": "weekly"}])
    assert weekly["median_salary"] == 2000 * 52
    assert any("52" in n for n in weekly["conversion_notes"])

    monthly = compute_salary_metrics([{"salary_min": 5000, "salary_max": 5000, "salary_period": "monthly"}])
    assert monthly["median_salary"] == 5000 * 12
    assert any("12" in n for n in monthly["conversion_notes"])

    annual = compute_salary_metrics([{"salary_min": 100000, "salary_max": 120000, "salary_period": "annual"}])
    assert annual["median_salary"] == 110000.0


def test_salary_missing_and_unknown_period_excluded():
    res = compute_salary_metrics(
        [
            {"id": "1", "salary_min": None, "salary_max": None},
            {"id": "2", "salary_min": 80000, "salary_max": 90000, "salary_period": "unknown"},
            {"id": "3", "salary_min": 100000, "salary_max": 100000, "salary_period": "annual"},
        ]
    )
    assert res["disclosed_count"] == 2
    assert res["missing_salary_count"] == 1
    assert res["excluded_unknown_period_count"] == 1
    assert res["records_used_count"] == 1
    assert res["median_salary"] == 100000.0


def test_salary_mixed_periods_and_description_cues():
    res = compute_salary_metrics(
        [
            {"id": "1", "salary_min": 50, "salary_max": 50, "description": "Pays $50 per hour"},
            {"id": "2", "salary_min": 104000, "salary_max": 104000, "description": "Annual base $104,000 per year"},
        ]
    )
    assert res["records_used_count"] == 2
    assert res["median_salary"] == 104000.0
    assert any("2,080" in n for n in res["conversion_notes"])


def test_salary_never_mixes_different_currencies():
    res = compute_salary_metrics(
        [
            {"id": "1", "salary_min": 100000, "salary_max": 100000, "salary_currency": "USD"},
            {"id": "2", "salary_min": 120000, "salary_max": 120000, "salary_currency": "USD"},
            {"id": "3", "salary_min": 2000000, "salary_max": 2000000, "salary_currency": "INR"},
        ]
    )
    assert res["currency"] == "USD"
    assert res["records_used_count"] == 2
    assert res["excluded_other_currency_count"] == 1
    assert res["median_salary"] == 110000.0
    assert any("non-USD" in n for n in res["conversion_notes"])


# --- 2. POSTING RECENCY TESTS ---

def test_posting_recency_buckets_and_invalid_dates():
    ref = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    postings = [
        {"created": (ref - timedelta(days=2)).isoformat()},
        {"created": (ref - timedelta(days=20)).isoformat()},
        {"created": (ref - timedelta(days=45)).isoformat()},
        {"created": ""},
        {"created": "not-a-valid-date"},
    ]
    rec = compute_recency_metrics(postings, reference_date=ref)
    assert rec["posted_last_7_days"] == 1
    assert rec["posted_last_7_days_pct"] == 20.0
    assert rec["posted_last_30_days"] == 2
    assert rec["posted_last_30_days_pct"] == 40.0
    assert rec["older_than_30_days"] == 1
    assert rec["older_than_30_days_pct"] == 20.0
    assert rec["unknown_date_count"] == 2
    assert rec["unknown_date_pct"] == 40.0
    assert rec["percentage_denominator"] == "total_postings"


# --- 3. REPORT SCHEMA, OUTLOOK REASON & STRUCTURED RECOMMENDATIONS ---

def test_report_outlook_reason_structured_rec_and_backward_compat():
    # Backward compatibility: old minimal call still validates
    legacy = TalentMarketReport(
        role="Data Analyst",
        location="Bangalore",
        hiring_outlook="Competitive",
        summary="Legacy summary.",
        salary=SalarySummary(),
        run_notes=RunNotes(),
    )
    assert legacy.hiring_outlook_reason == ""

    # Full Phase 2 report
    report = TalentMarketReport(
        role="Software Engineer",
        location="Austin, Texas",
        hiring_outlook="Competitive",
        hiring_outlook_reason="268 active postings with 100% salary disclosure indicate strong competition.",
        summary="Active market for Software Engineers in Austin.",
        demand_total_postings=268,
        recency=RecencySummary(
            posted_last_7_days=100,
            posted_last_7_days_pct=37.3,
            posted_last_30_days=220,
            posted_last_30_days_pct=82.1,
            older_than_30_days=48,
            older_than_30_days_pct=17.9,
            unknown_date_count=0,
            unknown_date_pct=0.0,
        ),
        salary=SalarySummary(currency="USD", disclosed_count=268, records_used_count=268, median_salary=165035.0),
        structured_recommendations=StructuredRecommendation(
            suggested_job_title="Senior Software Engineer",
            recommended_salary_band="USD 136,531 - USD 192,436 (annualized middle 50%)",
            lead_skills=["Java", "Linux", "AWS"],
            action_items=["Include salary band in job posting."],
            explanation="Grounded in 268 disclosed Austin postings.",
            evidence_counts={"postings_analyzed": 268, "salary_records_used": 268},
            confidence="High",
        ),
        recommendations=["Include salary band in job posting."],
        run_notes=RunNotes(total_unique_postings=268),
    )

    parsed = json.loads(report_to_json(report))
    assert parsed["hiring_outlook_reason"].startswith("268 active postings")
    assert parsed["structured_recommendations"]["suggested_job_title"] == "Senior Software Engineer"

    md = report_to_markdown(report)
    assert "268 active postings with 100% salary disclosure" in md
    assert "## Posting Recency" in md
    assert "## Structured Recommendations" in md


# --- 4. MAXIMUM CLARIFICATION GUARD TESTS ---

def test_clarification_guard_clear_and_single_resume():
    parsed_mock = MagicMock()
    parsed_mock.invoke.side_effect = [
        ParsedRequest(role="Data Analyst", location="Bangalore", clarification_needed=False),
    ]
    plan_mock = MagicMock()
    plan_mock.invoke.return_value = SearchPlanOutput(title_variations=["Data Analyst"], broadened_location="India")
    report_mock = MagicMock()
    report_mock.invoke.return_value = ReportNarrativeOutput(
        hiring_outlook="Competitive",
        hiring_outlook_reason="20 postings found.",
        summary="Summary.",
        insights=[MarketInsight(title="Demand", detail="20 postings", confidence="Medium", evidence_count=20)],
        recommendations=["Lead with SQL."],
    )
    mock_llm = MagicMock()
    mock_llm.with_structured_output.side_effect = lambda s: (
        parsed_mock if s is ParsedRequest else (plan_mock if s is SearchPlanOutput else report_mock)
    )
    mock_tool = MagicMock()
    mock_tool.invoke.return_value = {
        "jobs": [{"id": f"j{i}", "title": "Data Analyst", "company": f"C{i}", "location": "Bangalore"} for i in range(20)],
        "errors": [],
    }

    with patch("agent.nodes._get_llm", return_value=mock_llm), patch("agent.nodes.fetch_adzuna_jobs", mock_tool):
        graph = build_graph()
        res = graph.invoke(_base_state("Data Analyst in Bangalore"), config={"configurable": {"thread_id": "p2-clear"}})

    assert res["clarification_attempts"] == 0
    assert res["final_report"]["run_notes"]["clarification_attempts"] == 0


def test_clarification_guard_stops_after_two_vague_attempts():
    parsed_mock = MagicMock()
    # Initial vague + 2 vague answers -> always clarification_needed=True
    parsed_mock.invoke.return_value = ParsedRequest(
        role=None,
        location=None,
        clarification_needed=True,
        clarification_questions=["Please specify role and city."],
    )
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = parsed_mock
    mock_tool = MagicMock()

    with patch("agent.nodes._get_llm", return_value=mock_llm), patch("agent.nodes.fetch_adzuna_jobs", mock_tool):
        graph = build_graph()
        cfg = {"configurable": {"thread_id": "p2-max-clarify"}}

        # Attempt 1 pause
        pause1 = graph.invoke(_base_state("Need someone"), config=cfg)
        assert "__interrupt__" in pause1

        # Vague answer 1 -> Attempt 2 pause
        pause2 = graph.invoke(Command(resume="just tech"), config=cfg)
        assert "__interrupt__" in pause2

        # Vague answer 2 -> Graceful termination (max 2 attempts, never calls Adzuna!)
        final = graph.invoke(Command(resume="anywhere"), config=cfg)

    assert "__interrupt__" not in final
    assert final["clarification_attempts"] == 2
    assert final["clarification_stopped_early"] is True
    assert final["final_report"]["run_notes"]["clarification_attempts"] == 2
    assert final["final_report"]["run_notes"]["clarification_stopped_early"] is True
    assert mock_tool.invoke.call_count == 0
