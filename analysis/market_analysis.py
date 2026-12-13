"""Deduplication, salary/demand math, and batched skill analysis for 200+ postings."""

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

DEFAULT_BATCH_SIZE = 50

SALARY_PERIOD_MULTIPLIERS: Dict[str, int] = {
    "hourly": 2080,
    "daily": 260,
    "weekly": 52,
    "monthly": 12,
    "annual": 1,
}

_PERIOD_ALIAS_MAP: Dict[str, str] = {
    "hour": "hourly",
    "hourly": "hourly",
    "hr": "hourly",
    "day": "daily",
    "daily": "daily",
    "week": "weekly",
    "weekly": "weekly",
    "wk": "weekly",
    "month": "monthly",
    "monthly": "monthly",
    "mo": "monthly",
    "year": "annual",
    "yearly": "annual",
    "annual": "annual",
    "annually": "annual",
    "annum": "annual",
    "yr": "annual",
}

_PERIOD_DESCRIPTION_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(per\s+hour|/\s*hr\b|/\s*hour\b|hourly\s+rate|an\s+hour)\b", re.IGNORECASE), "hourly"),
    (re.compile(r"\b(per\s+day|/\s*day\b|daily\s+rate|a\s+day)\b", re.IGNORECASE), "daily"),
    (re.compile(r"\b(per\s+week|/\s*wk\b|/\s*week\b|weekly\s+pay|a\s+week)\b", re.IGNORECASE), "weekly"),
    (re.compile(r"\b(per\s+month|/\s*mo\b|/\s*month\b|monthly\s+salary|a\s+month)\b", re.IGNORECASE), "monthly"),
    (re.compile(r"\b(per\s+annum|per\s+year|p\.a\.|/\s*yr\b|/\s*year\b|annual\s+salary|yearly)\b", re.IGNORECASE), "annual"),
]

# Canonical skill mapping to merge spelling variations
SKILL_ALIASES: Dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "python": "Python",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "node": "Node.js",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "react": "React",
    "react.js": "React",
    "reactjs": "React",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "sql": "SQL",
    "nosql": "NoSQL",
    "mysql": "MySQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "redis": "Redis",
    "docker": "Docker",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "generative ai": "Generative AI / LLMs",
    "genai": "Generative AI / LLMs",
    "llm": "Generative AI / LLMs",
    "llms": "Generative AI / LLMs",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "fastapi": "FastAPI",
    "fast api": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "golang": "Go",
    "java": "Java",
    "c++": "C++",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "terraform": "Terraform",
    "git": "Git",
    "rest api": "REST API",
    "restful": "REST API",
    "graphql": "GraphQL",
    "linux": "Linux",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
}

# Precompile regex patterns for safe word-boundary matching
_SKILL_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (
        re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE),
        canonical,
    )
    for alias, canonical in sorted(
        SKILL_ALIASES.items(), key=lambda item: len(item[0]), reverse=True
    )
]


def normalize_skill(raw_skill: str) -> str:
    """Normalize a skill name and merge known spelling variations."""
    cleaned = " ".join((raw_skill or "").strip().split())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        return SKILL_ALIASES[lowered]
    return cleaned


def deduplicate_postings(postings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove duplicate job postings using Adzuna ID and (title, company, location)."""
    seen_ids: Set[str] = set()
    seen_fingerprints: Set[Tuple[str, str, str]] = set()
    unique: List[Dict[str, Any]] = []

    for job in postings:
        if not isinstance(job, dict):
            continue

        job_id = str(job.get("id") or "").strip()
        title = str(job.get("title") or "").strip().lower()
        company = str(job.get("company") or "").strip().lower()
        location = str(job.get("location") or "").strip().lower()
        fingerprint = (title, company, location)

        if job_id and job_id in seen_ids:
            continue
        if fingerprint in seen_fingerprints:
            continue

        if job_id:
            seen_ids.add(job_id)
        seen_fingerprints.add(fingerprint)
        unique.append(job)

    return unique


def _percentile(sorted_values: List[float], pct: float) -> float:
    """Calculate percentile using linear interpolation on a sorted non-empty list."""
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    index = (len(sorted_values) - 1) * pct
    low = int(index)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = index - low
    return sorted_values[low] + fraction * (sorted_values[high] - sorted_values[low])


def detect_salary_period(job: Dict[str, Any]) -> str:
    """Detect salary period using explicit metadata first, then description cues.

    Never classifies salary period using a numeric threshold alone.
    Returns one of: 'hourly', 'daily', 'weekly', 'monthly', 'annual', 'unknown'.
    """
    raw_period = job.get("salary_period")
    if raw_period is not None:
        cleaned = str(raw_period).strip().lower()
        if cleaned in _PERIOD_ALIAS_MAP:
            return _PERIOD_ALIAS_MAP[cleaned]
        return "unknown"

    text = f"{job.get('title') or ''} {job.get('description') or ''}".strip()
    if text:
        for pattern, period in _PERIOD_DESCRIPTION_PATTERNS:
            if pattern.search(text):
                return period

    # Adzuna API salaries without explicit period metadata are annual by default
    return "annual"


def compute_salary_metrics(
    postings: List[Dict[str, Any]],
    default_currency: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute annual-normalized salary metrics without mixing currencies or inventing data."""
    total = len(postings)
    disclosed_raw: List[Dict[str, Any]] = []
    excluded_unknown_period_count = 0
    period_counts: Counter = Counter()

    for job in postings:
        s_min = job.get("salary_min")
        s_max = job.get("salary_max")

        valid_min = float(s_min) if isinstance(s_min, (int, float)) and s_min > 0 else None
        valid_max = float(s_max) if isinstance(s_max, (int, float)) and s_max > 0 else None

        if valid_min is None and valid_max is None:
            continue

        midpoint = (
            (valid_min + valid_max) / 2.0
            if (valid_min is not None and valid_max is not None)
            else (valid_min if valid_min is not None else valid_max)
        )

        period = detect_salary_period(job)
        period_counts[period] += 1

        if period not in SALARY_PERIOD_MULTIPLIERS:
            excluded_unknown_period_count += 1
            continue

        currency = (
            str(job.get("salary_currency") or default_currency or "UNSPECIFIED")
            .strip()
            .upper()
        )
        multiplier = SALARY_PERIOD_MULTIPLIERS[period]
        disclosed_raw.append(
            {
                "original_min": valid_min,
                "original_max": valid_max,
                "original_midpoint": midpoint,
                "original_period": period,
                "annual_value": midpoint * multiplier,
                "currency": currency,
            }
        )

    disclosed_count = len(disclosed_raw) + excluded_unknown_period_count
    missing_count = total - disclosed_count
    disclosure_pct = round((disclosed_count / total) * 100.0, 1) if total > 0 else 0.0

    if not disclosed_raw:
        return {
            "currency": default_currency,
            "disclosed_count": disclosed_count,
            "missing_salary_count": missing_count,
            "records_used_count": 0,
            "excluded_unknown_period_count": excluded_unknown_period_count,
            "excluded_other_currency_count": 0,
            "salary_disclosure_pct": disclosure_pct,
            "median_salary": None,
            "middle_50_low": None,
            "middle_50_high": None,
            "min_salary": None,
            "max_salary": None,
            "period_breakdown": dict(period_counts),
            "conversion_notes": [],
        }

    # Prevent mixing different currencies: select the dominant currency
    currency_counts = Counter(item["currency"] for item in disclosed_raw)
    primary_currency = currency_counts.most_common(1)[0][0]
    primary_records = [item for item in disclosed_raw if item["currency"] == primary_currency]
    excluded_other_currency_count = len(disclosed_raw) - len(primary_records)

    annual_values = sorted(item["annual_value"] for item in primary_records)
    conversion_notes: List[str] = []
    used_periods = {item["original_period"] for item in primary_records}
    if "hourly" in used_periods:
        conversion_notes.append("Hourly salaries normalized to annual using 2,080 hours/year.")
    if "daily" in used_periods:
        conversion_notes.append("Daily salaries normalized to annual using 260 working days/year.")
    if "weekly" in used_periods:
        conversion_notes.append("Weekly salaries normalized to annual using 52 weeks/year.")
    if "monthly" in used_periods:
        conversion_notes.append("Monthly salaries normalized to annual using 12 months/year.")
    if excluded_unknown_period_count > 0:
        conversion_notes.append(
            f"Excluded {excluded_unknown_period_count} salary record(s) with unknown period."
        )
    if excluded_other_currency_count > 0:
        conversion_notes.append(
            f"Excluded {excluded_other_currency_count} salary record(s) in non-{primary_currency} currencies."
        )

    resolved_currency = None if primary_currency == "UNSPECIFIED" else primary_currency

    return {
        "currency": resolved_currency,
        "disclosed_count": disclosed_count,
        "missing_salary_count": missing_count,
        "records_used_count": len(annual_values),
        "excluded_unknown_period_count": excluded_unknown_period_count,
        "excluded_other_currency_count": excluded_other_currency_count,
        "salary_disclosure_pct": disclosure_pct,
        "median_salary": round(statistics.median(annual_values), 2),
        "middle_50_low": round(_percentile(annual_values, 0.25), 2),
        "middle_50_high": round(_percentile(annual_values, 0.75), 2),
        "min_salary": round(annual_values[0], 2),
        "max_salary": round(annual_values[-1], 2),
        "period_breakdown": dict(period_counts),
        "conversion_notes": conversion_notes,
    }


def compute_recency_metrics(
    postings: List[Dict[str, Any]],
    reference_date: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Compute posting recency counts and percentages in UTC."""
    ref = reference_date or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    else:
        ref = ref.astimezone(timezone.utc)

    total = len(postings)
    last_7 = 0
    last_30 = 0
    older_30 = 0
    unknown = 0

    for job in postings:
        raw_created = str(job.get("created") or "").strip()
        if not raw_created:
            unknown += 1
            continue
        try:
            iso_str = raw_created.replace("Z", "+00:00")
            dt = datetime.fromisoformat(iso_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
        except ValueError:
            unknown += 1
            continue

        age_days = (ref - dt).total_seconds() / 86400.0
        if age_days < 0:
            unknown += 1
        elif age_days <= 7.0:
            last_7 += 1
            last_30 += 1
        elif age_days <= 30.0:
            last_30 += 1
        else:
            older_30 += 1

    def _pct(count: int) -> float:
        return round((count / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "posted_last_7_days": last_7,
        "posted_last_7_days_pct": _pct(last_7),
        "posted_last_30_days": last_30,
        "posted_last_30_days_pct": _pct(last_30),
        "older_than_30_days": older_30,
        "older_than_30_days_pct": _pct(older_30),
        "unknown_date_count": unknown,
        "unknown_date_pct": _pct(unknown),
        "percentage_denominator": "total_postings",
    }


def compute_demand_metrics(
    postings: List[Dict[str, Any]],
    reference_date: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Summarize total posting volume, recency, top hiring companies, locations, and work types."""
    company_counts: Counter = Counter()
    location_counts: Counter = Counter()
    work_type_counts: Counter = Counter()

    for job in postings:
        company = str(job.get("company") or "Unknown Company").strip()
        location = str(job.get("location") or "Location not specified").strip()
        contract_time = str(job.get("contract_time") or "Not specified").strip()
        contract_type = str(job.get("contract_type") or "").strip()

        work_label = contract_time
        if contract_type and contract_type != "Not specified":
            work_label = f"{contract_time} ({contract_type})" if contract_time != "Not specified" else contract_type

        company_counts[company] += 1
        location_counts[location] += 1
        work_type_counts[work_label] += 1

    return {
        "total_postings": len(postings),
        "recency": compute_recency_metrics(postings, reference_date=reference_date),
        "top_companies": [
            {"name": name, "count": count}
            for name, count in company_counts.most_common(10)
        ],
        "top_locations": [
            {"name": name, "count": count}
            for name, count in location_counts.most_common(10)
        ],
        "work_type_breakdown": dict(work_type_counts),
    }


def _extract_skills_from_text(text: str) -> Set[str]:
    """Extract canonical skills from one posting's text, returning a deduplicated set."""
    found: Set[str] = set()
    if not text:
        return found
    for pattern, canonical in _SKILL_PATTERNS:
        if pattern.search(text):
            found.add(canonical)
    return found


def analyze_skills_in_batches(
    postings: List[Dict[str, Any]],
    batch_size: int = DEFAULT_BATCH_SIZE,
    llm_batch_extractor: Optional[
        Callable[[List[Dict[str, Any]]], Dict[int, List[str]]]
    ] = None,
) -> Dict[str, Any]:
    """Process postings in batches (supporting >200 postings) and count each skill once per posting."""
    total = len(postings)
    if total == 0:
        return {
            "batches_processed": 0,
            "batch_size": batch_size,
            "top_skills": [],
        }

    effective_batch_size = max(1, batch_size)
    combined_skill_counts: Counter = Counter()
    batches_processed = 0

    for start_idx in range(0, total, effective_batch_size):
        batch = postings[start_idx : start_idx + effective_batch_size]
        batches_processed += 1

        llm_skills_by_offset: Dict[int, List[str]] = {}
        if llm_batch_extractor is not None:
            llm_skills_by_offset = llm_batch_extractor(batch) or {}

        for offset, job in enumerate(batch):
            text = f"{job.get('title') or ''} {job.get('description') or ''}"
            # Using a set guarantees each skill is counted AT MOST ONCE per posting
            posting_skills: Set[str] = _extract_skills_from_text(text)

            for raw_skill in llm_skills_by_offset.get(offset, []):
                canonical = normalize_skill(raw_skill)
                if canonical:
                    posting_skills.add(canonical)

            for skill in posting_skills:
                combined_skill_counts[skill] += 1

    top_skills = [
        {
            "skill": skill,
            "count": count,
            "percentage": round((count / total) * 100.0, 1),
        }
        for skill, count in combined_skill_counts.most_common(20)
    ]

    return {
        "batches_processed": batches_processed,
        "batch_size": effective_batch_size,
        "top_skills": top_skills,
    }


def analyze_market(
    postings: List[Dict[str, Any]],
    batch_size: int = DEFAULT_BATCH_SIZE,
    llm_batch_extractor: Optional[
        Callable[[List[Dict[str, Any]]], Dict[int, List[str]]]
    ] = None,
    default_currency: Optional[str] = None,
    reference_date: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Run full market analysis: deduplicate, compute demand & salary stats, and batch-analyze skills."""
    unique_postings = deduplicate_postings(postings)
    demand = compute_demand_metrics(unique_postings, reference_date=reference_date)
    salary = compute_salary_metrics(unique_postings, default_currency=default_currency)
    skills = analyze_skills_in_batches(
        unique_postings,
        batch_size=batch_size,
        llm_batch_extractor=llm_batch_extractor,
    )

    return {
        "demand": demand,
        "salary": salary,
        "skills": skills,
        "unique_postings_count": len(unique_postings),
    }
