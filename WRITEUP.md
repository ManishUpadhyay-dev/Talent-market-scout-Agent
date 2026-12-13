# Talent Market Scout Agent — Technical Write-Up

## 1. Overview & Problem Solved
Talent Market Scout Agent is an AI-powered talent market research application that analyzes real job postings and generates evidence-backed hiring market reports. Recruiters and hiring managers often start with brief or ambiguous hiring requests (for example, *"Engineer, Texas"*) and spend hours manually searching job boards, removing duplicate postings, normalizing hourly vs. annual compensation, and identifying top skills.

**Talent Market Scout Agent** automates this end-to-end using **LangGraph**, **LangChain**, **Google Gemini (`gemini-3.5-flash-lite`)**, **Adzuna Jobs API**, **Pydantic v2**, and **Streamlit**. Given any hiring request, it clarifies missing details, asks the recruiter to approve or refine the search plan, fetches live postings through a model-bound `@tool`, analyzes 200+ postings in parallel batches, and produces Pydantic-validated JSON and Markdown market briefs.

---

## 2. Architecture & LangGraph Workflow
The agent is built as an explicit `StateGraph(ScoutState)` with `MemorySaver` (short-term thread checkpointing) and `InMemoryStore` (cross-thread recruiter preferences):

```text
START ──► intake ──(unclear, attempts < 2)──► clarify [interrupt()] ──► intake
            │                                   │ (attempts >= 2)
            │                                   ▼
            │                           clarification_limit ──► END
            ▼ (clear)
       plan_search ──► approve_plan [interrupt(): approve / edit / reject]
                            │ (approved)
                            ▼
                       fetch_agent (bind_tools) ◄──► tools (LangGraph ToolNode)
                            │
                            ▼
                     collect_results ──► deduplicate
                                             │
                       ┌──(few jobs & retries < 2)──► increment_retry ──► plan_search
                       ▼ (enough jobs or 2 retries used)
                prepare_analysis ──► [Send("analyze_batch")] (parallel, 50/batch)
                                             │
                                             ▼
                                      merge_analysis ──► generate_report ──► END
```

### Human-in-the-Loop Checkpoints
1. **Clarification Pause (`clarify_node`):** If `role` or `location` is missing/ambiguous, `interrupt()` pauses execution and asks 1–3 questions. Resuming with `Command(resume=...)` restores the exact thread from `MemorySaver`. `MAX_CLARIFICATION_ATTEMPTS = 2` prevents infinite loops and stops gracefully if details remain unclear.
2. **Search Plan Approval Pause (`approve_plan_node`):** Before any Adzuna API call runs, `interrupt()` presents the proposed title variations, location, country, filters, and strategy. The recruiter can **Approve**, **Edit** (up to `MAX_PLAN_REVISIONS = 3` with Pydantic validation), or **Reject** (graceful termination with zero API calls).

---

## 3. Tool Calling, Parallel Batching & Market Analysis
- **Model-Bound Tool Calling:** `fetch_adzuna_jobs` (`@tool(args_schema=AdzunaSearchInput)`) is bound to Gemini via `llm.bind_tools([fetch_adzuna_jobs])` and executed through LangGraph `ToolNode` (`MAX_TOOL_CALL_ITERATIONS = 3`, duplicate-call blocking, zero credential exposure).
- **Parallel Batch Skill Extraction:** `dispatch_batches` uses LangGraph's `Send` API to fan out chunks of `50` postings to `analyze_batch_node` (capped by `threading.Semaphore(3)` concurrency and `MAX_BATCH_LLM_RETRIES = 2`). Results merge deterministically via `Annotated[List[Dict[str, Any]], operator.add]`, using a per-posting `set` so skills (with aliases like `Postgres`/`PostgreSQL` merged) are counted at most once per posting, with deterministic regex fallback if an LLM batch fails.
- **Salary Normalization & Recency:** Converts hourly (`× 2,080`), daily (`× 260`), weekly (`× 52`), and monthly (`× 12`) salaries to annual using explicit metadata or description cues (never numeric thresholds alone), excludes unknown periods and secondary currencies, and computes median, min, max, 25th/75th percentiles, and UTC posting recency (`7d`, `30d`, `>30d`, `unknown`).

---

## 4. Memory Design & Privacy Boundaries
- **Implemented:** `MemorySaver` stores per-thread state for `interrupt()`/`Command(resume=...)`. `InMemoryStore` (`agent/memory_store.py`) stores only 4 allowlisted recruiter preferences (`default_location`, `preferred_currency`, `preferred_work_type`, `preferred_experience`) under isolated `("recruiters", recruiter_id)` namespaces. Explicit user inputs always override memory, missing job titles are never guessed, and API keys/passwords/PII are stripped.
- **Boundary:** `InMemoryStore` is in-process only and resets on application restart. Swapping `create_store()` to a persistent backend (e.g., `PostgresStore`) is a future production enhancement.

---

## 5. Testing, Setup & Known Limitations
- **Automated Tests:** Verified offline with `pytest -v` (mocked LLM & Adzuna HTTP) and `pip check`.
- **Setup & Run:** Install dependencies (`pip install -r requirements.txt` with `streamlit>=1.45.0,<1.50.0` for Windows compatibility), add `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` to `.env`, and run `streamlit run app.py` or `python main.py`.
- **Known Limitations:** `InMemoryStore` does not persist across process restarts; Adzuna salary period metadata is often omitted in API snippets (requiring description cues or annual default); and the agent is not yet deployed to a public cloud URL.
