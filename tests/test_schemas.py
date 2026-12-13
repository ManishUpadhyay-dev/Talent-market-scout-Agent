"""Regression tests for schemas/report.py (Pydantic validation, JSON & Markdown)."""

import json

import pytest
from pydantic import ValidationError

from schemas.report import (
    MarketInsight,
    RunNotes,
    SalarySummary,
    SkillDemandItem,
    TalentMarketReport,
    report_to_json,
    report_to_markdown,
)


def test_invalid_hiring_outlook_rejected():
    with pytest.raises(ValidationError):
        TalentMarketReport(
            role="Data Analyst",
            location="Bangalore",
            hiring_outlook="UnknownOutlook",
            summary="Test summary.",
            salary=SalarySummary(),
            run_notes=RunNotes(),
        )


def test_valid_report_json_and_markdown_generation():
    report = TalentMarketReport(
        role="Data Analyst",
        location="Bangalore",
        hiring_outlook="Competitive",
        summary="Strong demand for Data Analysts in Bangalore.",
        demand_total_postings=235,
        salary=SalarySummary(
            currency="INR",
            disclosed_count=73,
            missing_salary_count=162,
            salary_disclosure_pct=31.1,
            median_salary=1150000.0,
            middle_50_low=750000.0,
            middle_50_high=1600000.0,
            min_salary=100000.0,
            max_salary=5000000.0,
        ),
        top_skills=[SkillDemandItem(skill="SQL", count=42, percentage=17.9)],
        top_companies=[{"name": "Wissen Technology", "count": 5}],
        insights=[
            MarketInsight(
                title="SQL leads demand",
                detail="SQL appears in 42 postings.",
                confidence="High",
                evidence_count=42,
            )
        ],
        recommendations=["Lead job descriptions with SQL and Python."],
        run_notes=RunNotes(
            retries_used=0,
            batches_processed=5,
            total_unique_postings=235,
            clarification_asked=False,
        ),
    )

    json_str = report_to_json(report)
    parsed = json.loads(json_str)
    assert parsed["hiring_outlook"] == "Competitive"
    assert parsed["demand_total_postings"] == 235

    md_str = report_to_markdown(report)
    assert "# Talent Market Scout Report: Data Analyst (Bangalore)" in md_str
    assert "**Hiring Outlook:** `Competitive`" in md_str
    assert "Confidence: High | Evidence: 42 postings" in md_str
    assert "## Run Notes" in md_str
