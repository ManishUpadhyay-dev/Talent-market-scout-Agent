# Demo Walkthrough Script (3–5 Minutes)

## 0:00 – 0:45 | Introduction & Architecture Overview
- **On Screen:** Open `README.md` / `agent/graph.py` briefly, then switch to the running Streamlit app (`http://localhost:8501`).
- **Say:**
  > "Hi! This is the **Talent Market Scout Agent**, an AI-powered talent market research application that analyzes real job postings and generates evidence-backed hiring market reports. Built with LangGraph, LangChain, Google Gemini, Adzuna Jobs API, Pydantic, and Streamlit, it clarifies vague inputs, pauses for search-plan approval, fetches live postings via a model-bound `@tool` and `ToolNode`, analyzes 200+ postings in parallel using LangGraph's `Send` API, and outputs a Pydantic-validated JSON and Markdown brief."

---

## 0:45 – 1:45 | Demo 1: Clear Request + Search Plan Approval
- **On Screen:** In Streamlit (`http://localhost:8501`), enter:
  - **Target Role:** `Data Analyst`
  - **Target Location:** `Bangalore`
  - **Experience:** `Mid-level`
  - **Work Type:** `Full-time`
  - **Currency:** `INR`
  - Click **Run Talent Market Scout**.
- **Point Out:**
  - It skips clarification because role and location are clear.
  - It pauses at **Search Plan Approval** (`Awaiting approval` status) *before* making any Adzuna API call.
  - Show the proposed title variations, location, country (`in`), filters, and strategy.
- **Action:** Click **Approve Plan**.
- **Point Out (when report loads):**
  - Hiring Outlook spotlight card + `hiring_outlook_reason`.
  - Total unique postings, salary disclosure rate, annualized median & middle 50%.
  - **Demand & Salary** (including UTC posting recency), **Top Skills** (once per posting, aliases merged), **Insights** (confidence + evidence counts), and **Download JSON / Markdown**.

---

## 1:45 – 3:15 | Demo 2: Ambiguous Request + Clarification + Plan Edit
- **On Screen:** Enter only `Engineer` in **Notes** (leave Role/Location blank) and click **Run Talent Market Scout**.
- **Say:**
  > "When a request is vague, the graph pauses at `clarify_node` using `interrupt()` and saves state in `MemorySaver`."
- **Action:** Show the 1–2 clarification questions, type `Software Engineer, Austin, Senior`, and click **Continue Search**.
- **Point Out:**
  - Resumes the exact same `thread_id` via `Command(resume=...)`.
  - Pauses at **Search Plan Approval**.
- **Action:** Click **Edit Plan**, change location or date range (or demonstrate **Reject Plan** to show graceful cancellation with zero API calls), save edits, then click **Approve Plan**.

---

## 3:15 – 4:15 | Architecture, Memory & Test Proof
- **On Screen:** Show `Recruiter Preferences` expander in Streamlit (saved `InMemoryStore` preferences across threads) and run `pytest -v` in terminal.
- **Say:**
  > "Long-term recruiter preferences are isolated per recruiter ID in `InMemoryStore` without ever storing API keys. Under the hood, `fetch_agent` uses `llm.bind_tools([fetch_adzuna_jobs])` + `ToolNode`, and `dispatch_batches` fans out 50-posting batches in parallel via `Send` and `operator.add`. Finally, our full `pytest` suite passes offline with mocked APIs."
