"""Regression tests for analysis/market_analysis.py."""

from analysis.market_analysis import (
    analyze_market,
    compute_salary_metrics,
    deduplicate_postings,
    normalize_skill,
)


def test_deduplicate_postings_by_id_and_fingerprint():
    postings = [
        {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
        {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
        {"id": "2", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
        {"id": "3", "title": "Backend Engineer", "company": "Beta", "location": "London"},
    ]
    unique = deduplicate_postings(postings)
    assert len(unique) == 2
    assert {p["id"] for p in unique} == {"1", "3"}


def test_salary_metrics_missing_salaries_never_invented():
    postings = [
        {"id": "1", "title": "Role A"},
        {"id": "2", "title": "Role B", "salary_min": None, "salary_max": None},
    ]
    metrics = compute_salary_metrics(postings)
    assert metrics["disclosed_count"] == 0
    assert metrics["missing_salary_count"] == 2
    assert metrics["salary_disclosure_pct"] == 0.0
    assert metrics["median_salary"] is None
    assert metrics["middle_50_low"] is None
    assert metrics["middle_50_high"] is None


def test_salary_metrics_median_and_middle_50():
    postings = [
        {"id": "1", "salary_min": 100, "salary_max": 100},
        {"id": "2", "salary_min": 200, "salary_max": 200},
        {"id": "3", "salary_min": 300, "salary_max": 300},
        {"id": "4", "salary_min": 400, "salary_max": 400},
        {"id": "5", "salary_min": None, "salary_max": None},
    ]
    metrics = compute_salary_metrics(postings)
    assert metrics["disclosed_count"] == 4
    assert metrics["missing_salary_count"] == 1
    assert metrics["salary_disclosure_pct"] == 80.0
    assert metrics["median_salary"] == 250.0
    assert metrics["middle_50_low"] == 175.0
    assert metrics["middle_50_high"] == 325.0
    assert metrics["min_salary"] == 100.0
    assert metrics["max_salary"] == 400.0


def test_skill_merging_once_per_posting_and_batching_over_200():
    assert normalize_skill("Postgres") == "PostgreSQL"
    assert normalize_skill("PostgreSQL") == "PostgreSQL"
    assert normalize_skill("k8s") == "Kubernetes"

    postings = []
    for i in range(220):
        postings.append(
            {
                "id": str(i + 1),
                "title": f"Backend Engineer {i}",
                "company": f"Co {i % 5}",
                "location": "London",
                "description": (
                    "Requires Python, Postgres, PostgreSQL, psql, and Kubernetes (k8s)."
                    if i < 100
                    else "Requires Python and Docker."
                ),
                "salary_min": 70000 if i < 110 else None,
                "salary_max": 90000 if i < 110 else None,
                "contract_time": "full_time",
            }
        )

    result = analyze_market(postings, batch_size=50)
    assert result["unique_postings_count"] == 220
    assert result["skills"]["batches_processed"] == 5
    skills_map = {item["skill"]: item["count"] for item in result["skills"]["top_skills"]}
    assert skills_map["PostgreSQL"] == 100
    assert skills_map["Python"] == 220
    assert skills_map["Docker"] == 120
