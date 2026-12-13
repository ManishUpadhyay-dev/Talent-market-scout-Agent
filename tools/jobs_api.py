"""LangChain @tool for fetching real job postings from the Adzuna Jobs API."""

import os
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from pydantic import BaseModel, Field

load_dotenv()

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
DEFAULT_TIMEOUT_SECONDS = 15

# Supported Adzuna country codes verified for this integration
SUPPORTED_COUNTRIES: Dict[str, str] = {
    "in": "India",
    "us": "United States",
    "gb": "United Kingdom",
    "ca": "Canada",
    "au": "Australia",
    "de": "Germany",
    "sg": "Singapore",
}

# Supported Adzuna country codes mapped from common country/city names
LOCATION_COUNTRY_MAP = {
    "india": "in",
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "noida": "in",
    "greater noida": "in",
    "gurgaon": "in",
    "gurugram": "in",
    "kolkata": "in",
    "ahmedabad": "in",
    "jaipur": "in",
    "kochi": "in",
    "indore": "in",
    "chandigarh": "in",
    "mohali": "in",
    "uk": "gb",
    "united kingdom": "gb",
    "london": "gb",
    "manchester": "gb",
    "us": "us",
    "usa": "us",
    "united states": "us",
    "new york": "us",
    "san francisco": "us",
    "austin": "us",
    "seattle": "us",
    "canada": "ca",
    "toronto": "ca",
    "vancouver": "ca",
    "australia": "au",
    "sydney": "au",
    "melbourne": "au",
    "germany": "de",
    "berlin": "de",
    "singapore": "sg",
}


def infer_country_code(location: str, explicit_country: Optional[str] = None) -> Optional[str]:
    """Return a valid Adzuna 2-letter country code from explicit input or location text.

    Returns None when country is not explicitly provided and cannot be inferred.
    """
    if explicit_country and len(explicit_country.strip()) == 2:
        return explicit_country.strip().lower()

    loc_lower = (location or "").lower()
    for keyword, code in LOCATION_COUNTRY_MAP.items():
        if keyword in loc_lower:
            return code
    return None


def _normalize_job(raw_job: Dict[str, Any]) -> Dict[str, Any]:
    """Clean a single raw Adzuna job posting and safely handle missing fields."""
    company_info = raw_job.get("company")
    location_info = raw_job.get("location")
    category_info = raw_job.get("category")

    company_name = (
        company_info.get("display_name")
        if isinstance(company_info, dict)
        else None
    )
    location_name = (
        location_info.get("display_name")
        if isinstance(location_info, dict)
        else None
    )
    category_label = (
        category_info.get("label")
        if isinstance(category_info, dict)
        else None
    )

    salary_min = raw_job.get("salary_min")
    salary_max = raw_job.get("salary_max")
    salary_period = raw_job.get("salary_period")
    salary_currency = raw_job.get("salary_currency")

    return {
        "id": str(raw_job.get("id") or "").strip(),
        "title": str(raw_job.get("title") or "Untitled Role").strip(),
        "company": str(company_name or "Unknown Company").strip(),
        "location": str(location_name or "Location not specified").strip(),
        "description": str(raw_job.get("description") or "").strip(),
        "salary_min": float(salary_min) if salary_min is not None else None,
        "salary_max": float(salary_max) if salary_max is not None else None,
        "salary_period": str(salary_period).strip().lower() if salary_period else None,
        "salary_currency": str(salary_currency).strip().upper() if salary_currency else None,
        "salary_is_predicted": str(raw_job.get("salary_is_predicted") or "0") == "1",
        "contract_type": str(raw_job.get("contract_type") or "Not specified").strip(),
        "contract_time": str(raw_job.get("contract_time") or "Not specified").strip(),
        "category": str(category_label or "Uncategorized").strip(),
        "created": str(raw_job.get("created") or "").strip(),
        "redirect_url": str(raw_job.get("redirect_url") or "").strip(),
    }


class AdzunaSearchInput(BaseModel):
    """Validated input schema for the Adzuna Jobs API tool (never includes credentials)."""

    job_title: str = Field(..., description="Target job title to search (e.g., 'Data Analyst').")
    location: str = Field(default="", description="Target city, region, or country.")
    country: str = Field(default="", description="Optional 2-letter Adzuna country code (e.g., 'in', 'gb', 'us').")
    max_pages: int = Field(default=5, ge=1, le=10, description="Maximum pages to fetch (up to 50 results per page).")
    results_per_page: int = Field(default=50, ge=1, le=50, description="Number of results per page (1-50).")
    max_days_old: Optional[int] = Field(default=None, ge=1, description="Optional maximum posting age in days.")


@tool(args_schema=AdzunaSearchInput)
def fetch_adzuna_jobs(
    job_title: str,
    location: str = "",
    country: str = "",
    max_pages: int = 5,
    results_per_page: int = 50,
    max_days_old: Optional[int] = None,
) -> Dict[str, Any]:
    """Fetch real job postings from the Adzuna Jobs API using job title and location.

    Handles pagination, missing fields, timeouts, and HTTP/network errors.
    Never generates fake job postings.
    """
    load_dotenv()
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()

    if not app_id or not app_key:
        return {
            "jobs": [],
            "total_available": 0,
            "pages_fetched": 0,
            "country": infer_country_code(location, country),
            "errors": [
                "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in .env file."
            ],
        }

    if not job_title or not job_title.strip():
        return {
            "jobs": [],
            "total_available": 0,
            "pages_fetched": 0,
            "country": infer_country_code(location, country),
            "errors": ["Job title cannot be empty when calling Adzuna API."],
        }

    country_code = infer_country_code(location, country)
    if not country_code:
        return {
            "jobs": [],
            "total_available": 0,
            "pages_fetched": 0,
            "country": "",
            "errors": [
                "Country could not be determined from location. Please select a country explicitly."
            ],
        }
    per_page = max(1, min(results_per_page, 50))
    total_pages = max(1, max_pages)

    all_jobs: List[Dict[str, Any]] = []
    errors: List[str] = []
    total_available = 0
    pages_fetched = 0

    for page in range(1, total_pages + 1):
        url = f"{ADZUNA_BASE_URL}/{country_code}/search/{page}"
        params: Dict[str, Any] = {
            "app_id": app_id,
            "app_key": app_key,
            "what": job_title.strip(),
            "results_per_page": per_page,
            "content-type": "application/json",
        }
        if location and location.strip():
            params["where"] = location.strip()
        if max_days_old is not None and max_days_old > 0:
            params["max_days_old"] = int(max_days_old)

        try:
            response = requests.get(url, params=params, timeout=DEFAULT_TIMEOUT_SECONDS)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.Timeout:
            errors.append(
                f"Adzuna API timed out after {DEFAULT_TIMEOUT_SECONDS}s on page {page}."
            )
            break
        except requests.exceptions.ConnectionError:
            errors.append(f"Network connection error while reaching Adzuna API on page {page}.")
            break
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            if status in (401, 403):
                errors.append("Adzuna API authentication failed (check ADZUNA_APP_ID and ADZUNA_APP_KEY).")
            elif status == 429:
                errors.append(f"Adzuna API rate limit reached on page {page}. Returning jobs fetched so far.")
            else:
                errors.append(f"Adzuna API HTTP error {status} on page {page}.")
            break
        except ValueError:
            errors.append(f"Adzuna API returned invalid JSON on page {page}.")
            break
        except requests.exceptions.RequestException as exc:
            errors.append(f"Unexpected request error on page {page}: {exc}")
            break

        pages_fetched += 1
        if page == 1:
            total_available = int(data.get("count") or 0)

        raw_results = data.get("results") or []
        if not raw_results:
            break

        for raw_job in raw_results:
            if isinstance(raw_job, dict):
                all_jobs.append(_normalize_job(raw_job))

        if total_available and len(all_jobs) >= total_available:
            break

    return {
        "jobs": all_jobs,
        "total_available": total_available,
        "pages_fetched": pages_fetched,
        "country": country_code,
        "errors": errors,
    }
