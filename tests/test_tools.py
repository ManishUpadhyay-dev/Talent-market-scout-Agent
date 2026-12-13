"""Regression tests for tools/jobs_api.py (Adzuna tool validation & error handling)."""

import os
from unittest.mock import MagicMock, patch

import requests

from tools.jobs_api import _normalize_job, fetch_adzuna_jobs, infer_country_code


def test_infer_country_code():
    assert infer_country_code("Bangalore, India") == "in"
    assert infer_country_code("London, UK") == "gb"
    assert infer_country_code("Austin", explicit_country="US") == "us"
    assert infer_country_code("Remote") == "us"


def test_adzuna_tool_missing_credentials():
    with patch.dict(os.environ, {"ADZUNA_APP_ID": "", "ADZUNA_APP_KEY": ""}):
        result = fetch_adzuna_jobs.invoke({"job_title": "Data Analyst", "location": "Bangalore"})
    assert result["jobs"] == []
    assert result["pages_fetched"] == 0
    assert len(result["errors"]) == 1
    assert "ADZUNA_APP_ID" in result["errors"][0]


def test_adzuna_tool_empty_job_title_validation():
    with patch.dict(os.environ, {"ADZUNA_APP_ID": "dummy_id", "ADZUNA_APP_KEY": "dummy_key"}):
        result = fetch_adzuna_jobs.invoke({"job_title": "   ", "location": "London"})
    assert result["jobs"] == []
    assert len(result["errors"]) == 1
    assert "empty" in result["errors"][0].lower()


def test_normalize_job_handles_missing_fields():
    clean = _normalize_job({"id": 101, "title": "Backend Engineer", "company": None, "location": {}})
    assert clean["id"] == "101"
    assert clean["title"] == "Backend Engineer"
    assert clean["company"] == "Unknown Company"
    assert clean["location"] == "Location not specified"
    assert clean["salary_min"] is None
    assert clean["salary_max"] is None


def test_adzuna_tool_pagination_and_timeout():
    page1 = MagicMock()
    page1.raise_for_status.return_value = None
    page1.json.return_value = {
        "count": 3,
        "results": [{"id": "1", "title": "Dev 1"}, {"id": "2", "title": "Dev 2"}],
    }
    page2 = MagicMock()
    page2.raise_for_status.return_value = None
    page2.json.return_value = {"count": 3, "results": [{"id": "3", "title": "Dev 3"}]}

    with patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}):
        with patch("tools.jobs_api.requests.get", side_effect=[page1, page2]):
            res = fetch_adzuna_jobs.invoke(
                {"job_title": "Python Developer", "location": "London", "max_pages": 3, "results_per_page": 2}
            )
    assert len(res["jobs"]) == 3
    assert res["pages_fetched"] == 2
    assert res["country"] == "gb"
    assert res["errors"] == []

    with patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}):
        with patch("tools.jobs_api.requests.get", side_effect=requests.exceptions.Timeout("timeout")):
            res_timeout = fetch_adzuna_jobs.invoke({"job_title": "Python Developer", "location": "New York"})
    assert res_timeout["jobs"] == []
    assert "timed out" in res_timeout["errors"][0].lower()
