"""Quick standalone test script for verifying live Adzuna Jobs API connectivity."""

import os
from pathlib import Path

import requests
from dotenv import load_dotenv


def main() -> None:
    """Call Adzuna API for Data Analyst jobs in Bangalore and print results safely."""
    env_path = Path(__file__).resolve().with_name(".env")
    load_dotenv(dotenv_path=env_path)

    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()

    if not app_id or not app_key:
        print("Error: Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in .env file.")
        return

    url = "https://api.adzuna.com/v1/api/jobs/in/search/1"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": 5,
        "what": "Data Analyst",
        "where": "Bangalore",
    }

    try:
        response = requests.get(url, params=params, timeout=15)
        print(f"HTTP Status Code: {response.status_code}")
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.Timeout:
        print("Error: Adzuna API request timed out after 15 seconds.")
        return
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to Adzuna API. Check your internet connection.")
        return
    except requests.exceptions.HTTPError:
        print(f"Error: Adzuna API returned HTTP {response.status_code}.")
        return
    except ValueError:
        print("Error: Adzuna API returned invalid JSON.")
        return
    except requests.exceptions.RequestException as exc:
        print(f"Error: Unexpected request failure: {type(exc).__name__}")
        return

    jobs = data.get("results") or []
    print(f"Number of jobs returned: {len(jobs)}")
    print("-" * 50)

    for idx, job in enumerate(jobs, start=1):
        title = (job.get("title") or "Untitled Role").strip()
        company_info = job.get("company")
        company = (
            company_info.get("display_name")
            if isinstance(company_info, dict)
            else None
        ) or "Unknown Company"
        print(f"{idx}. {title} — {company}")


if __name__ == "__main__":
    main()
