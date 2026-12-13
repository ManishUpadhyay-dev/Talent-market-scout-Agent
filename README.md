# Talent Market Scout Agent

Talent Market Scout Agent is an AI-powered talent market research application that analyzes real job postings and generates evidence-backed hiring market reports. Built with **LangGraph**, **LangChain**, **Google Gemini (`gemini-3.5-flash-lite`)**, **Adzuna Jobs API**, **Pydantic v2**, and **Streamlit**, it turns any hiring request into a structured brief covering demand volume, posting recency, annualized salary benchmarks, most-requested skills, and hiring outlook.

---

## 1. Problem Statement

Recruiters and hiring managers often start with brief or ambiguous hiring requests (for example, *"Engineer, Texas"*) and spend hours manually searching job boards, removing duplicate postings, normalizing hourly vs. annual salaries, and identifying key skills.

**Talent Market Scout Agent** automates this workflow end to end:
- Clarifies ambiguous requests using human-in-the-loop `interrupt()` / `Command(resume=...)` (up to 2 attempts).
- Generates a structured search plan and pauses for recruiter **Approve / Edit / Reject** before calling the jobs API.
- Fetches real, live job postings through a model-bound `@tool` and LangGraph `ToolNode`.
- Deduplicates postings and retries broader searches automatically (up to a maximum of **2 retries**).
- Processes postings in parallel batches of 50 using LangGraph's `Send` API and outputs **Pydantic-validated JSON** and **Markdown** reports.

---

## 2. Technologies Used

- **Python 3.13+**
- **LangGraph (`StateGraph`, `interrupt()`, `Command`, `ToolNode`, `Send`, `MemorySaver`, `InMemoryStore`)**
- **LangChain (`langchain-core`, `langchain-google-genai`, `@tool`, `bind_tools()`)**
- **Google Gemini (`gemini-3.5-flash-lite`)**
- **Adzuna Jobs API**
- **Pydantic v2**
- **Streamlit (`>=1.45.0,<1.50.0`)**
- **python-dotenv**, **requests**, **pytest**

---

## 3. Architecture & LangGraph Workflow

The agent is orchestrated as an explicit `StateGraph(ScoutState)` in `agent/graph.py` with a typed `ScoutState` (`agent/state.py`):

```text
  [START]
     │
     ▼
  intake (parse_and_check_node — loads/applies InMemoryStore preferences)
     │
     ├──(unclear & attempts < 2)──► clarify [interrupt()] ──(Command(resume=...))──┐
     │                                                                           │
     │◄──────────────────────────────────────────────────────────────────────────┘
     │
     ├──(still unclear after 2 attempts)──► clarification_limit ──► [END]
     │
     ▼ (request is clear)
  plan_search ──► approve_plan [interrupt(): approve / edit / reject, max 3 revisions]
                       │
                       ├──(reject)──► plan_rejected ──► [END]
                       │
                       ▼ (approve)
                  fetch_agent (llm.bind_tools([fetch_adzuna_jobs])) ◄──► tools (ToolNode)
                       │
                       ▼
                  collect_results ──► deduplicate
                                           │
                       ┌──(postings < 15 & retries < 2)──► increment_retry ──► plan_search
                       ▼ (enough postings or 2 retries used)
                  prepare_analysis ──► [Send("analyze_batch")] (parallel, 50/batch, Semaphore(3))
                                           │
                                           ▼
                                    merge_analysis (operator.add reducer) ──► generate_report ──► [END]
```

### Memory Architecture
- **`MemorySaver` (Short-Term Thread Checkpointer):** Persists graph state per `thread_id` so `interrupt()` pauses and `Command(resume=...)` resumes on the exact same thread.
- **`InMemoryStore` (Long-Term Session Preferences):** Isolated per `("recruiters", recruiter_id)` namespace in `agent/memory_store.py`. Stores only 4 allowlisted fields (`default_location`, `preferred_currency`, `preferred_work_type`, `preferred_experience`). Explicit inputs always override memory, missing job titles are never guessed, and API keys/PII are never stored.

---

## 4. Market Analysis Features

- **Demand & Posting Recency (`analysis/market_analysis.py`):** Counts total unique postings (deduplicated by Adzuna `id` and `(title, company, location)`), top hiring companies, locations, and UTC posting recency (`posted_last_7_days`, `posted_last_30_days`, `older_than_30_days`, `unknown_date_count` with percentages over `total_postings`).
- **Salary Normalization:** Supports `hourly` (`× 2,080`), `daily` (`× 260`), `weekly` (`× 52`), `monthly` (`× 12`), and `annual` (`× 1`) conversions using explicit metadata or description cues (never numeric thresholds alone). Excludes `unknown` periods and secondary currencies, computing `median_salary`, `min_salary`, `max_salary`, 25th/75th percentiles (`middle_50_low`, `middle_50_high`), `records_used_count`, and `salary_disclosure_pct`.
- **Skills Analysis:** Parallel `Send` batches of 50 extract technical skills via Gemini (`BatchSkillExtractionOutput`) with deterministic regex fallback (`SKILL_ALIASES`, merging variations like `Postgres`/`PostgreSQL`) and a per-posting `set` so each skill is counted at most once per posting.
- **Hiring Outlook & Structured Recommendations:** Outputs `hiring_outlook` (`Favourable`, `Competitive`, or `Hard to fill`), a dedicated evidence-backed `hiring_outlook_reason`, confidence-tagged `insights` with `evidence_count`, and `StructuredRecommendation` (`suggested_job_title`, `recommended_salary_band`, `lead_skills`, `action_items`, `explanation`, `evidence_counts`, `confidence`).

---

## 5. Folder Structure

```text
talent-market-scout/
│
├── app.py                      # Streamlit web UI (3D globe, preferences, dual interrupts, downloads)
├── main.py                     # Interactive CLI runner supporting clarification & plan approval
├── test_adzuna.py              # Standalone Adzuna API connectivity test script
├── requirements.txt            # Pinned Python dependencies (streamlit<1.50.0 for Windows)
├── .env                        # Local API keys (git-ignored; never commit)
├── .env.example                # Safe template for required environment variables
├── .gitignore                  # Excludes .env, caches, venvs, and generated outputs
├── README.md                   # Project documentation
├── WRITEUP.md                  # Concise 1-page technical write-up
├── DEMO_SCRIPT.md              # 3–5 minute demo walkthrough script
│
├── agent/
│   ├── __init__.py
│   ├── state.py                # TypedDict ScoutState with add_messages & operator.add reducers
│   ├── graph.py                # StateGraph wiring with MemorySaver and InMemoryStore
│   ├── nodes.py                # Intake, clarify, plan, approve, tool-calling, Send batch & report nodes
│   ├── prompts.py              # System prompts for Gemini LLM
│   └── memory_store.py         # LangGraph Store abstraction & allowlist sanitizer
│
├── tools/
│   ├── __init__.py
│   └── jobs_api.py             # LangChain @tool with AdzunaSearchInput schema & error handling
│
├── analysis/
│   ├── __init__.py
│   └── market_analysis.py      # Deduplication, salary normalization, recency & skill batching
│
├── schemas/
│   ├── __init__.py
│   └── report.py               # Pydantic models + JSON & Markdown formatters
│
├── tests/                      # Automated pytest suite (mocked offline unit & graph tests)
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
│
├── output/                     # Saved CLI report artifacts
└── samples/
    ├── clear_request/          # Sample A live outputs (report.json, report.md, questions_and_answers.md)
    └── ambiguous_request/      # Sample B live outputs (report.json, report.md, questions_and_answers.md)
```

---

## 6. Setup & Installation

1. **Navigate to the project directory:**
   ```bash
   cd talent-market-scout
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: `requirements.txt` pins `streamlit>=1.45.0,<1.50.0` to avoid Windows `WinError 206` path-length issues in nested folders.)*

---

## 7. Environment Variable Configuration

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Add your own keys to `.env`:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key
   ADZUNA_APP_ID=your_adzuna_app_id
   ADZUNA_APP_KEY=your_adzuna_app_key
   ```
   Never commit `.env` or place real API keys in source files.

3. Optional Adzuna connectivity check:
   ```bash
   python test_adzuna.py
   ```

---

## 8. Running the Application

### Option A: Streamlit Web UI
```bash
streamlit run app.py
```
Open **http://localhost:8501** in your browser.

### Option B: Command-Line Interface (`main.py`)
- Interactive mode:
  ```bash
  python main.py
  ```
- Direct request with arguments:
  ```bash
  python main.py --request "Data Analyst in Bangalore, INR" --format markdown
  ```
  Use `--format json` for JSON output or `--no-approval` to skip the search-plan approval pause.

---

## 9. Running Automated Tests

Run the offline `pytest` suite (mocks Gemini and Adzuna; no API keys required):
```bash
pytest tests -v
```
Verify dependency compatibility:
```bash
pip check
```
To run the optional live Gemini + Adzuna integration test (`test_live_gemini_tool_calling_optional`):
```bash
# PowerShell: $env:RUN_LIVE_TESTS="1"; pytest tests -v
# Bash: RUN_LIVE_TESTS=1 pytest tests -v
```

---

## 10. Sample Runs (`samples/`)

Pre-executed live runs validated against `TalentMarketReport`:

- **`samples/clear_request/` (`Data Analyst, Bangalore, Mid-level, Full-time, INR`):**
  - Skipped clarification, paused for search-plan approval, approved, and analyzed **191 unique postings** across **4 batches** (`Competitive` hiring outlook).
- **`samples/ambiguous_request/` (`Engineer, Texas` → clarified with `Software Engineer, Austin, Senior`):**
  - Paused at `clarify_node` with **2 clarification questions**, resumed on the same thread via `Command(resume=...)`, paused for search-plan approval, approved, and analyzed **143 unique postings** across **3 batches** (`Competitive` hiring outlook).

---

## 11. Known Limitations

- **In-Process Memory Only:** `InMemoryStore` and `MemorySaver` store data in RAM and do not persist across application restarts.
- **Optional Live Integration Testing:** Automated `pytest` runs mock Gemini and Adzuna by default; live tool-calling tests require setting `RUN_LIVE_TESTS=1` with valid `.env` keys.
- **Not Yet Deployed:** The application runs locally via Streamlit or CLI and is not yet configured for cloud deployment.
- **Adzuna Period Metadata:** When Adzuna omits explicit `salary_period` metadata and no description period cue is present, disclosed salaries default to annual.
