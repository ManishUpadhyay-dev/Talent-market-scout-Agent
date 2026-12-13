"""Pydantic models for request parsing, job postings, and final JSON/Markdown reports."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

HiringOutlook = Literal["Favourable", "Competitive", "Hard to fill"]
ConfidenceLevel = Literal["High", "Medium", "Low"]


class ParsedRequest(BaseModel):
    """Structured hiring requirements extracted from the user's request."""

    role: Optional[str] = Field(
        default=None,
        description="Target job title or role (e.g., 'Backend Engineer', 'Data Scientist').",
    )
    location: Optional[str] = Field(
        default=None,
        description="Target city, region, or country (e.g., 'Bangalore, India', 'London, UK').",
    )
    experience: Optional[str] = Field(
        default=None,
        description="Experience level or years (e.g., 'Senior', '3-5 years').",
    )
    work_type: Optional[str] = Field(
        default=None,
        description="Work arrangement or employment type (e.g., 'remote', 'hybrid', 'full-time').",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Salary currency code if mentioned or implied (e.g., 'INR', 'USD', 'GBP').",
    )
    clarification_needed: bool = Field(
        default=False,
        description="True if role or location is missing or too vague to search jobs accurately.",
    )
    clarification_questions: List[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 concise questions to ask the user when clarification_needed is True.",
    )


class SearchPlanOutput(BaseModel):
    """LLM-generated job title variations and location broadening options."""

    title_variations: List[str] = Field(
        default_factory=list,
        description="3 to 5 relevant job title variations ordered from specific to broad.",
    )
    broadened_location: str = Field(
        default="",
        description="Wider geographic fallback (e.g., state or country) if city-level search is too narrow.",
    )
    rationale: str = Field(
        default="",
        description="Brief explanation of why these title variations and locations were selected.",
    )


class PostingSkillExtraction(BaseModel):
    """Skills and experience signals extracted from a single job posting."""

    posting_id: str = Field(..., description="Exact posting ID from the input batch.")
    skills: List[str] = Field(
        default_factory=list,
        description="Technical skills, tools, and frameworks explicitly mentioned in the posting.",
    )
    experience_signals: List[str] = Field(
        default_factory=list,
        description="Experience level or years signals explicitly mentioned (e.g., 'Senior', '3+ years').",
    )


class BatchSkillExtractionOutput(BaseModel):
    """Structured LLM output for one batch of up to 50 job postings."""

    items: List[PostingSkillExtraction] = Field(default_factory=list)


class SearchPlanEditInput(BaseModel):
    """Validated user edits to the proposed job search plan."""

    title_variations: List[str] = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    experience: Optional[str] = None
    work_type: Optional[str] = None
    currency: Optional[str] = None
    date_range_days: int = Field(default=30, ge=1, le=365)
    max_pages: int = Field(default=5, ge=1, le=10)
    results_per_page: int = Field(default=50, ge=1, le=50)


class MarketInsight(BaseModel):
    """Single market insight backed by a confidence level and posting evidence count."""

    title: str = Field(..., min_length=1)
    detail: str = Field(..., min_length=1)
    confidence: ConfidenceLevel
    evidence_count: int = Field(..., ge=0, description="Number of postings supporting this insight.")


class RecencySummary(BaseModel):
    """Posting age distribution computed in UTC against total unique postings."""

    posted_last_7_days: int = Field(default=0, ge=0)
    posted_last_7_days_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    posted_last_30_days: int = Field(default=0, ge=0)
    posted_last_30_days_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    older_than_30_days: int = Field(default=0, ge=0)
    older_than_30_days_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    unknown_date_count: int = Field(default=0, ge=0)
    unknown_date_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    percentage_denominator: str = "total_postings"


class SalarySummary(BaseModel):
    """Annual-normalized salary statistics computed from disclosed postings (None when missing)."""

    currency: Optional[str] = None
    disclosed_count: int = Field(default=0, ge=0)
    missing_salary_count: int = Field(default=0, ge=0)
    records_used_count: int = Field(default=0, ge=0)
    excluded_unknown_period_count: int = Field(default=0, ge=0)
    excluded_other_currency_count: int = Field(default=0, ge=0)
    salary_disclosure_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    median_salary: Optional[float] = None
    middle_50_low: Optional[float] = None
    middle_50_high: Optional[float] = None
    min_salary: Optional[float] = None
    max_salary: Optional[float] = None
    period_breakdown: Dict[str, int] = Field(default_factory=dict)


class SkillDemandItem(BaseModel):
    """Frequency of a canonical skill counted at most once per posting."""

    skill: str = Field(..., min_length=1)
    count: int = Field(..., ge=0)
    percentage: float = Field(..., ge=0.0, le=100.0)


class StructuredRecommendation(BaseModel):
    """Evidence-backed hiring recommendation grounded in actual report data."""

    suggested_job_title: str = Field(..., min_length=1)
    recommended_salary_band: str = Field(..., min_length=1)
    lead_skills: List[str] = Field(default_factory=list)
    action_items: List[str] = Field(default_factory=list)
    explanation: str = Field(..., min_length=1)
    evidence_counts: Dict[str, int] = Field(default_factory=dict)
    confidence: ConfidenceLevel


class RunNotes(BaseModel):
    """Execution metadata, retries, clarification history, and any API/data warnings."""

    retries_used: int = Field(default=0, ge=0, le=2)
    batches_processed: int = Field(default=0, ge=0)
    total_unique_postings: int = Field(default=0, ge=0)
    clarification_asked: bool = False
    clarification_attempts: int = Field(default=0, ge=0, le=2)
    clarification_stopped_early: bool = False
    clarification_history: List[Dict[str, str]] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    data_limitations: List[str] = Field(default_factory=list)


class ReportNarrativeOutput(BaseModel):
    """LLM-generated narrative sections validated before assembling TalentMarketReport."""

    hiring_outlook: HiringOutlook
    hiring_outlook_reason: str = Field(default="")
    summary: str = Field(..., min_length=1)
    insights: List[MarketInsight] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


class TalentMarketReport(BaseModel):
    """Validated final report for the Talent Market Scout Agent."""

    role: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    hiring_outlook: HiringOutlook
    hiring_outlook_reason: str = ""
    summary: str = Field(..., min_length=1)
    demand_total_postings: int = Field(default=0, ge=0)
    recency: Optional[RecencySummary] = None
    salary: SalarySummary
    top_skills: List[SkillDemandItem] = Field(default_factory=list)
    top_companies: List[Dict[str, Any]] = Field(default_factory=list)
    insights: List[MarketInsight] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    structured_recommendations: Optional[StructuredRecommendation] = None
    run_notes: RunNotes


def report_to_json(report: TalentMarketReport) -> str:
    """Serialize a Pydantic-validated TalentMarketReport to formatted JSON."""
    return report.model_dump_json(indent=2)


def _fmt_money(value: Optional[float], currency: Optional[str]) -> str:
    """Format a numeric salary or return 'Not disclosed' when missing."""
    if value is None:
        return "Not disclosed"
    prefix = f"{currency} " if currency else ""
    return f"{prefix}{value:,.0f}"


def report_to_markdown(report: TalentMarketReport) -> str:
    """Render a validated TalentMarketReport into clean, readable Markdown."""
    cur = report.salary.currency
    outlook_line = f"**Hiring Outlook:** `{report.hiring_outlook}`"
    if report.hiring_outlook_reason:
        outlook_line += f" — {report.hiring_outlook_reason}"

    lines: List[str] = [
        f"# Talent Market Scout Report: {report.role} ({report.location})",
        "",
        outlook_line,
        "",
        "## Executive Summary",
        report.summary,
        "",
        "## Demand & Compensation Snapshot (Annualized)",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Total Unique Postings Analyzed | {report.demand_total_postings} |",
        f"| Salary Disclosure Rate | {report.salary.salary_disclosure_pct}% ({report.salary.disclosed_count} disclosed / {report.salary.missing_salary_count} missing) |",
        f"| Salary Records Used in Annual Stats | {report.salary.records_used_count} |",
        f"| Median Annual Salary | {_fmt_money(report.salary.median_salary, cur)} |",
        f"| Middle 50% (25th - 75th Percentile) | {_fmt_money(report.salary.middle_50_low, cur)} to {_fmt_money(report.salary.middle_50_high, cur)} |",
        f"| Min / Max Disclosed Annual | {_fmt_money(report.salary.min_salary, cur)} / {_fmt_money(report.salary.max_salary, cur)} |",
        "",
    ]

    if report.recency is not None:
        rec = report.recency
        lines.extend([
            f"## Posting Recency (UTC; denominator = {rec.percentage_denominator})",
            "| Window | Postings | % of Total |",
            "| :--- | :---: | :---: |",
            f"| Last 7 Days | {rec.posted_last_7_days} | {rec.posted_last_7_days_pct}% |",
            f"| Last 30 Days | {rec.posted_last_30_days} | {rec.posted_last_30_days_pct}% |",
            f"| Older Than 30 Days | {rec.older_than_30_days} | {rec.older_than_30_days_pct}% |",
            f"| Unknown / Missing Date | {rec.unknown_date_count} | {rec.unknown_date_pct}% |",
            "",
        ])

    if report.top_skills:
        lines.extend([
            "## Most-Requested Skills",
            "| Skill | Postings | % of Postings |",
            "| :--- | :---: | :---: |",
        ])
        for item in report.top_skills[:15]:
            lines.append(f"| {item.skill} | {item.count} | {item.percentage}% |")
        lines.append("")

    if report.top_companies:
        lines.extend(["## Top Hiring Companies"])
        for comp in report.top_companies[:10]:
            lines.append(f"- **{comp.get('name', 'Unknown')}**: {comp.get('count', 0)} postings")
        lines.append("")

    if report.insights:
        lines.extend(["## Key Market Insights"])
        for ins in report.insights:
            lines.append(
                f"- **{ins.title}** *(Confidence: {ins.confidence} | Evidence: {ins.evidence_count} postings)*: {ins.detail}"
            )
        lines.append("")

    if report.structured_recommendations is not None:
        sr = report.structured_recommendations
        lines.extend([
            "## Structured Recommendations",
            f"- **Suggested Job Title:** {sr.suggested_job_title}",
            f"- **Recommended Salary Band:** {sr.recommended_salary_band}",
            f"- **Lead Skills:** {', '.join(sr.lead_skills) if sr.lead_skills else 'None identified'}",
            f"- **Confidence:** {sr.confidence} *(Evidence: {sr.evidence_counts})*",
            f"- **Rationale:** {sr.explanation}",
        ])
        for item in sr.action_items:
            lines.append(f"  - {item}")
        lines.append("")
    elif report.recommendations:
        lines.extend(["## Recommendations"])
        for rec in report.recommendations:
            lines.append(f"- {rec}")
        lines.append("")

    lines.extend([
        "## Run Notes",
        f"- **Retries Used:** {report.run_notes.retries_used} / 2",
        f"- **Batches Processed:** {report.run_notes.batches_processed}",
        f"- **Total Unique Postings:** {report.run_notes.total_unique_postings}",
        f"- **Clarification Asked:** {'Yes' if report.run_notes.clarification_asked else 'No'} ({report.run_notes.clarification_attempts} / 2 attempts)",
    ])

    if report.run_notes.clarification_history:
        lines.append("- **Clarification History:**")
        for idx, entry in enumerate(report.run_notes.clarification_history, start=1):
            lines.append(f"  - Attempt {idx}: Q: {entry.get('questions', '')} | A: {entry.get('answer', '')}")

    if report.run_notes.data_limitations:
        lines.append("- **Data Limitations:**")
        for note in report.run_notes.data_limitations:
            lines.append(f"  - {note}")

    if report.run_notes.errors:
        lines.append("- **API / Execution Warnings:**")
        for err in report.run_notes.errors:
            lines.append(f"  - {err}")

    return "\n".join(lines)
