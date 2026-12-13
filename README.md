# Talent Market Scout Agent

**Talent Market Scout Agent** is an AI-powered talent market research application that analyzes real job postings and produces evidence-backed hiring market reports. Built with **Python**, **LangGraph**, **LangChain**, **Google Gemini**, the **Adzuna Jobs API**, and **Streamlit**, it turns natural language hiring requests into structured compensation benchmarks, demand metrics, skill trends, and hiring outlook briefs.

---

## Features

- **Natural Language Hiring Request Intake:** Extracts job role, location, experience level, work type, and currency from free-text or structured form inputs into a typed `ScoutState`.
- **AI Clarification with Human-in-the-Loop Pause:** Detects ambiguous requests and pauses via LangGraph `interrupt()`, asking 1–3 targeted questions and resuming on the exact same thread with `Command(resume=...)` (capped at 2 clarification attempts).
- **Search-Plan Approval, Editing & Rejection:** Pauses before calling the jobs API so the user can **Approve**, **Edit** (up to 3 validated revisions), or **Reject** the proposed title variations, location, and filters.
- **Gemini Tool Calling with Adzuna:** Binds `fetch_adzuna_jobs` (`@tool` with Pydantic `AdzunaSearchInput`) to Gemini using `llm.bind_tools()` and executes calls through LangGraph `ToolNode` with retry and error guards.
- **Job Deduplication & Broadening Retries:** Removes duplicate listings by job ID and `(title, company, location)` fingerprint, and automatically broadens search criteria up to 2 times if too few postings are returned.
- **Parallel Skill Extraction Using LangGraph `Send`:** Fans out 50-posting batches concurrently via the `Send` API (`Semaphore(3)` concurrency cap), merges results deterministically with `operator.add`, normalizes skill aliases (e.g., `Postgres` / `PostgreSQL`), and counts each skill at most once per posting with regex fallback.
- **Salary Normalization & Posting Recency:** Converts hourly (`× 2,080`), daily (`× 260`), weekly (`× 52`), and monthly (`× 12`) pay to annual figures using explicit metadata or description cues, isolates currencies, and computes UTC posting recency (`7d`, `30d`, `>30d`, `unknown`).
- **Hiring Outlook & Structured Recommendations:** Produces one hiring outlook (`Favourable`, `Competitive`, or `Hard to fill`) with an evidence-backed `hiring_outlook_reason`, confidence-tagged insights, and `StructuredRecommendation`.
- **JSON & Markdown Report Generation:** Validates every report through Pydantic (`TalentMarketReport`) and exports both formatted JSON and readable Markdown.
- **Recruiter Preference Memory:** Stores per-recruiter preferences (`default_location`, `preferred_currency`, `preferred_work_type`, `preferred_experience`) in LangGraph `InMemoryStore` while keeping explicit inputs as the override and never storing secrets or PII.

---

## Application Architecture

The workflow is implemented as an explicit `StateGraph(ScoutState)` in `agent/graph.py` with `MemorySaver` for thread-level checkpointing and `InMemoryStore` for cross-thread preference memory:

```mermaid
flowchart TD
    START([Start]) --> intake[intake: parse_and_check_node]
    intake -->|unclear & attempts < 2| clarify["clarify: interrupt()"]
    clarify -->|"Command(resume=...)"| intake
    intake -->|still unclear after 2 attempts| clarify_limit[clarification_limit] --> END([End])
    intake -->|clear| plan_search[plan_search]

    plan_search --> approve_plan["approve_plan: interrupt()"]
    approve_plan -->|edit| approve_plan
    approve_plan -->|reject| plan_rejected[plan_rejected] --> END
    approve_plan -->|approve| fetch_agent["fetch_agent: bind_tools()"]

    fetch_agent -->|tool_calls| tools[tools: ToolNode]
    tools --> fetch_agent
    fetch_agent -->|done| collect_results[collect_results] --> deduplicate[deduplicate]

    deduplicate -->|"few jobs & retries < 2"| increment_retry[increment_retry] --> plan_search
    deduplicate -->|enough jobs or 2 retries| prepare_analysis[prepare_analysis]

    prepare_analysis -->|"Send() 50-posting batches"| analyze_batch[analyze_batch]
    analyze_batch -->|"operator.add"| merge_analysis[merge_analysis]
    merge_analysis --> generate_report[generate_report] --> END
```

- **Typed State (`agent/state.py`):** `ScoutState` tracks extracted requirements, clarification counters, search plan state, `add_messages` conversation history, `batch_results` (`operator.add` reducer), market analysis, and final reports.
- **Tools (`tools/jobs_api.py`):** `fetch_adzuna_jobs` handles pagination, country inference, missing fields, timeouts, and HTTP errors (`401`, `429`, `5xx`) without exposing credentials to the LLM.
- **Checkpoints & Memory (`agent/graph.py`, `agent/memory_store.py`):** `MemorySaver` enables pause/resume on a `thread_id`; `InMemoryStore` isolates recruiter preferences under `("recruiters", recruiter_id)`.

---

## Tech Stack

- **Language:** Python 3.11+ (tested on Python 3.13.5)
- **Orchestration:** LangGraph (`StateGraph`, `ToolNode`, `Send`, `interrupt`, `Command`, `MemorySaver`, `InMemoryStore`)
- **LLM & Tooling:** LangChain (`langchain-core`, `langchain-google-genai`), Google Gemini (`gemini-3.5-flash-lite`)
- **Jobs Data:** Adzuna Jobs API (`requests`)
- **Validation & Schemas:** Pydantic v2
- **Web UI:** Streamlit (`>=1.45.0,<1.50.0`), Three.js / `globe.gl` (interactive 3D globe)
- **Configuration & Testing:** `python-dotenv`, `pytest`

---

## Project Structure

```text
Talent-market-scout-Agent/
├── app.py                      # Streamlit web UI with 3D globe, preference controls & downloads
├── main.py                     # Interactive CLI runner supporting clarification & plan approval
├── test_adzuna.py              # Standalone Adzuna API connectivity test script
├── requirements.txt            # Pinned Python dependencies
├── .env.example                # Environment variable template
├── .gitignore                  # Excludes .env, virtual environments, caches, and output artifacts
├── README.md                   # Project documentation
├── WRITEUP.md                  # Concise architecture and engineering write-up
├── agent/
│   ├── __init__.py
│   ├── state.py                # TypedDict ScoutState with reducers
│   ├── graph.py                # StateGraph definition with MemorySaver & InMemoryStore
│   ├── nodes.py                # Graph nodes and conditional routers
│   ├── prompts.py              # System prompts for Gemini
│   └── memory_store.py         # LangGraph Store helpers and allowlist sanitizer
├── analysis/
│   ├── __init__.py
│   └── market_analysis.py      # Deduplication, salary normalization, recency & skill batching
├── schemas/
│   ├── __init__.py
│   └── report.py               # Pydantic models, JSON serializer & Markdown formatter
├── tools/
│   ├── __init__.py
│   └── jobs_api.py             # Adzuna @tool with Pydantic args_schema and error handling
├── tests/                      # Automated pytest suite (mocked offline tests)
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_tools.py
│   ├── test_analysis.py
│   ├── test_schemas.py
│   ├── test_graph.py
│   ├── test_phase2.py
│   ├── test_phase3a.py
│   ├── test_phase3b.py
│   ├── test_phase4a.py
│   ├── test_phase4b.py
│   └── test_phase5.py
├── output/                     # Local output folder for CLI reports (.gitkeep tracked)
└── samples/
    ├── clear_request/          # Saved clear-request demonstration outputs
    └── ambiguous_request/      # Saved ambiguous-request demonstration outputs
```

---

## Requirements

- **Python:** 3.11 or higher (verified on **Python 3.13.5** with `requirements.txt`)
- **Google Gemini API Key:** `GOOGLE_API_KEY` (from Google AI Studio)
- **Adzuna API Credentials:** `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` (from the Adzuna Developer Portal)

---

## Clone the Repository

```bash
git clone https://github.com/ManishUpadhyay-dev/Talent-market-scout-Agent.git
cd Talent-market-scout-Agent
```

---

## Installation

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Environment Configuration

1. Copy `.env.example` to `.env`:
   - **Windows (PowerShell):** `Copy-Item .env.example .env`
   - **macOS / Linux:** `cp .env.example .env`

2. Open `.env` and fill in your own credentials:

```env
GOOGLE_API_KEY=your_gemini_api_key
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
```

Never commit `.env` or hardcode API keys in source files. Users must create their own `.env` from `.env.example`.

Optional API connectivity diagnostic (verifies Adzuna credentials before running the full agent):

```bash
python test_adzuna.py
```

---

## Run the Application

### Streamlit Web UI

```bash
python -m streamlit run app.py
```

Open **http://localhost:8501** in your browser.

### Command-Line Interface (CLI)

Interactive mode:

```bash
python main.py
```

Direct request with options:

```bash
python main.py --request "Data Analyst in Bangalore, INR" --format markdown
```

Available flags: `--request` / `-r`, `--format {markdown,json}` / `-f`, `--recruiter-id`, and `--no-approval`.

---

## Run Tests

Run the offline `pytest` suite (uses mocked Gemini and Adzuna responses; no API keys required):

```bash
python -m pytest tests -v
python -m pip check
```

To run the optional live Gemini + Adzuna integration test (`test_live_gemini_tool_calling_optional`), ensure `.env` is configured and set `RUN_LIVE_TESTS=1`:

- **Windows (PowerShell):**
  ```powershell
  $env:RUN_LIVE_TESTS="1"; python -m pytest tests -v
  ```
- **macOS / Linux:**
  ```bash
  RUN_LIVE_TESTS=1 python -m pytest tests -v
  ```

---

## Sample Outputs

Saved demonstration runs (not automatically refreshed live results) are included in `samples/`:

- **Clear Request (`Data Analyst, Bangalore, Mid-level, Full-time, INR`):**
  - [samples/clear_request/report.json](samples/clear_request/report.json)
  - [samples/clear_request/report.md](samples/clear_request/report.md)
  - [samples/clear_request/questions_and_answers.md](samples/clear_request/questions_and_answers.md)
- **Ambiguous Request (`Engineer, Texas` → clarified with `Software Engineer, Austin, Senior`):**
  - [samples/ambiguous_request/report.json](samples/ambiguous_request/report.json)
  - [samples/ambiguous_request/report.md](samples/ambiguous_request/report.md)
  - [samples/ambiguous_request/questions_and_answers.md](samples/ambiguous_request/questions_and_answers.md)

---

## Deployment

This application is not currently deployed to a public URL. To deploy `app.py` on **Streamlit Community Cloud**:

1. Push the repository to GitHub (ensuring `.env` is excluded).
2. Create a new app in Streamlit Community Cloud pointing to `app.py`.
3. Add `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` in **App Settings → Secrets** rather than committing any credentials.

---

## Limitations

- **In-Process Memory:** `InMemoryStore` and `MemorySaver` store data in RAM and do not persist across application restarts.
- **External CDN Assets for 3D Globe:** The 3D globe in `app.py` loads `three`, `globe.gl`, `world-atlas`, and avatar images over HTTPS; offline environments will not render the 3D globe.
- **API Credentials Required for Live Runs:** Live job fetching and LLM analysis require valid `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` values in `.env`.
- **Salary Disclosure Dependency:** Compensation benchmarks are calculated strictly from postings that disclose salary information; low disclosure rates narrow the statistical sample.

---

## Future Improvements

- **Persistent Storage:** Swap `create_store()` and `MemorySaver` to persistent backends (such as `PostgresStore` / `PostgresSaver`) for durable cross-restart memory.
- **Deployment & Monitoring:** Add hosted deployment with structured logging and latency/rate-limit telemetry.
- **Additional Data Providers:** Extend `tools/` with additional public jobs APIs to broaden geographic and role coverage.

---

## Contributing & License

Contributions are welcome via **GitHub Issues** and **Pull Requests**. Please avoid committing `.env` files or API credentials.

This repository currently has **no explicit open-source license**.
