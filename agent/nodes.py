"""Node functions and conditional edge routers for the Talent Market Scout graph."""

import json
import os
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt
from pydantic import ValidationError

from agent.memory_store import get_recruiter_preferences, save_recruiter_preferences

from agent.prompts import (
    BATCH_SKILLS_SYSTEM_PROMPT,
    PARSE_REQUEST_SYSTEM_PROMPT,
    REPORT_SYSTEM_PROMPT,
    SEARCH_PLAN_SYSTEM_PROMPT,
    TOOL_FETCH_SYSTEM_PROMPT,
)
from agent.state import ScoutState
from analysis.market_analysis import (
    DEFAULT_BATCH_SIZE,
    _extract_skills_from_text,
    compute_demand_metrics,
    compute_salary_metrics,
    deduplicate_postings,
    normalize_skill,
)
from schemas.report import (
    BatchSkillExtractionOutput,
    MarketInsight,
    ParsedRequest,
    RecencySummary,
    ReportNarrativeOutput,
    RunNotes,
    SalarySummary,
    SearchPlanEditInput,
    SearchPlanOutput,
    SkillDemandItem,
    StructuredRecommendation,
    TalentMarketReport,
    report_to_markdown,
)
from tools.jobs_api import AdzunaSearchInput, fetch_adzuna_jobs, infer_country_code

load_dotenv()

MAX_SEARCH_RETRIES = 2
MAX_CLARIFICATION_ATTEMPTS = 2
MAX_PLAN_REVISIONS = 3
MAX_TOOL_CALL_ITERATIONS = 3
MAX_CONCURRENT_BATCHES = 3
MAX_BATCH_LLM_RETRIES = 2
MIN_RELEVANT_POSTINGS = 15
DEFAULT_TARGET_POSTINGS = 220

_BATCH_SEMAPHORE = threading.Semaphore(MAX_CONCURRENT_BATCHES)


def _get_llm() -> ChatGoogleGenerativeAI:
    """Create a Gemini chat model instance using GOOGLE_API_KEY from .env."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Missing GOOGLE_API_KEY in .env file.")
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
        temperature=0,
    )


def _build_combined_request(state: ScoutState) -> str:
    """Combine the initial user request with any clarification answers."""
    parts = [f"Initial request: {state['user_request']}"]
    questions = state.get("clarification_questions") or []
    answers = state.get("clarification_answers") or []

    for idx, answer in enumerate(answers):
        q_text = questions[idx] if idx < len(questions) else f"Follow-up {idx + 1}"
        parts.append(f"Question asked: {q_text}\nUser answer: {answer}")

    return "\n\n".join(parts)


def validate_mandatory_inputs(state: Dict[str, Any]) -> List[str]:
    """Validate all 6 mandatory search inputs on the backend."""
    missing: List[str] = []
    if not str(state.get("role") or "").strip():
        missing.append("Job Title / Role is required.")
    if not str(state.get("country") or "").strip():
        missing.append("Country is required.")
    if not str(state.get("location") or "").strip():
        missing.append("Target City / Location is required.")
    exp = str(state.get("experience") or "").strip()
    if not exp or exp.startswith("Select"):
        missing.append("Experience Level is required.")
    wt = str(state.get("work_type") or "").strip()
    if not wt or wt.startswith("Select"):
        missing.append("Employment Type is required.")
    if not str(state.get("currency") or "").strip():
        missing.append("Currency is required.")
    return missing


def parse_and_check_node(
    state: ScoutState,
    *,
    store: Optional[BaseStore] = None,
) -> Dict[str, Any]:
    """Extract hiring requirements, apply optional Store preferences, and check clarity."""
    if state.get("strict_validation"):
        validation_errors = validate_mandatory_inputs(state)
        if validation_errors:
            raise ValueError("Mandatory input validation failed: " + " ".join(validation_errors))

    combined_text = _build_combined_request(state)
    llm = _get_llm().with_structured_output(ParsedRequest)

    parsed: ParsedRequest = llm.invoke(
        [
            SystemMessage(content=PARSE_REQUEST_SYSTEM_PROMPT),
            HumanMessage(content=combined_text),
        ]
    )

    # Never invent or recall a missing job role from memory
    role = parsed.role.strip() if parsed.role else None

    # Explicit current input always overrides memory
    explicit_location = (parsed.location.strip() if parsed.location else None) or state.get("location")
    explicit_experience = (parsed.experience.strip() if parsed.experience else None) or state.get("experience")
    explicit_work_type = (parsed.work_type.strip() if parsed.work_type else None) or state.get("work_type")
    explicit_currency = (parsed.currency.strip() if parsed.currency else None) or state.get("currency")

    memory_enabled = state.get("memory_enabled", True)
    recruiter_id = state.get("recruiter_id") or "default_recruiter"
    applied_preferences: Dict[str, str] = {}

    location = explicit_location
    experience = explicit_experience
    work_type = explicit_work_type
    currency = explicit_currency

    if memory_enabled and store is not None:
        saved_prefs = get_recruiter_preferences(store, recruiter_id)
        if not location and saved_prefs.get("default_location"):
            location = saved_prefs["default_location"]
            applied_preferences["default_location"] = location
        if not currency and saved_prefs.get("preferred_currency"):
            currency = saved_prefs["preferred_currency"]
            applied_preferences["preferred_currency"] = currency
        if not work_type and saved_prefs.get("preferred_work_type"):
            work_type = saved_prefs["preferred_work_type"]
            applied_preferences["preferred_work_type"] = work_type
        if not experience and saved_prefs.get("preferred_experience"):
            experience = saved_prefs["preferred_experience"]
            applied_preferences["preferred_experience"] = experience

        # Persist explicit preferences for future threads (allowlisted fields only)
        if any([explicit_location, explicit_currency, explicit_work_type, explicit_experience]):
            save_recruiter_preferences(
                store,
                recruiter_id,
                {
                    "default_location": explicit_location,
                    "preferred_currency": explicit_currency,
                    "preferred_work_type": explicit_work_type,
                    "preferred_experience": explicit_experience,
                },
            )

    # Enforce rule: if LLM flags ambiguity or role/location is missing, we must clarify
    needs_clarification = parsed.clarification_needed or not role or not location
    questions: List[str] = list(parsed.clarification_questions or [])[:3]

    if needs_clarification and not questions:
        if not role:
            questions.append("What specific job role or title are you hiring for?")
        if not location:
            questions.append("Which city, region, or country are you hiring in?")

    return {
        "role": role,
        "location": location,
        "country": (state.get("country") or "").strip().lower() or None,
        "experience": experience,
        "work_type": work_type,
        "currency": currency,
        "applied_preferences": applied_preferences,
        "clarification_needed": needs_clarification,
        "clarification_questions": questions if needs_clarification else [],
    }


def clarify_node(state: ScoutState) -> Dict[str, Any]:
    """Pause the graph using LangGraph interrupt() and wait for Command(resume=...)."""
    questions = state.get("clarification_questions") or [
        "Could you please specify the job role and location you are hiring for?"
    ]

    # Graph pauses here and saves state in MemorySaver.
    # When resumed with Command(resume="..."), interrupt() returns the user's answer.
    user_answer = interrupt({"questions": questions[:3]})

    existing_answers = list(state.get("clarification_answers") or [])
    existing_answers.append(str(user_answer).strip())
    attempts = int(state.get("clarification_attempts") or 0) + 1

    return {
        "clarification_answers": existing_answers,
        "clarification_attempts": attempts,
        "clarification_needed": False,
    }


def route_after_parse(state: ScoutState) -> str:
    """Route to 'clarify', 'clarification_limit' (after 2 attempts), or 'plan_search'."""
    if state.get("clarification_needed", False):
        attempts = int(state.get("clarification_attempts") or 0)
        if attempts < MAX_CLARIFICATION_ATTEMPTS:
            return "clarify"
        return "clarification_limit"
    return "plan_search"


def _build_clarification_history(state: ScoutState) -> List[Dict[str, str]]:
    """Pair asked clarification questions with user answers for RunNotes."""
    questions = state.get("clarification_questions") or []
    answers = state.get("clarification_answers") or []
    history: List[Dict[str, str]] = []
    for idx, ans in enumerate(answers):
        q_text = questions[idx] if idx < len(questions) else "; ".join(questions)
        history.append({"questions": q_text, "answer": ans})
    return history


def clarification_limit_node(state: ScoutState) -> Dict[str, Any]:
    """Stop gracefully when request remains ambiguous after MAX_CLARIFICATION_ATTEMPTS."""
    role = state.get("role") or "Unspecified Role"
    location = state.get("location") or "Unspecified Location"
    attempts = int(state.get("clarification_attempts") or 0)
    history = _build_clarification_history(state)

    reason = (
        f"Stopped gracefully after {attempts} clarification attempts because "
        "target role or location remained unclear."
    )
    report = TalentMarketReport(
        role=role,
        location=location,
        hiring_outlook="Hard to fill",
        hiring_outlook_reason=reason,
        summary=(
            "Unable to run a job market search because required hiring details "
            "(role and/or location) were still unclear after 2 clarification attempts. "
            "No missing details were invented and no API calls were made."
        ),
        demand_total_postings=0,
        salary=SalarySummary(currency=state.get("currency")),
        insights=[
            MarketInsight(
                title="Clarification limit reached",
                detail=reason,
                confidence="Low",
                evidence_count=0,
            )
        ],
        recommendations=[
            "Restart with a clear job role (e.g., 'Software Engineer') and target city/country (e.g., 'Austin, Texas')."
        ],
        run_notes=RunNotes(
            retries_used=0,
            batches_processed=0,
            total_unique_postings=0,
            clarification_asked=bool(history),
            clarification_attempts=attempts,
            clarification_stopped_early=True,
            clarification_history=history,
            data_limitations=[reason],
        ),
    )

    return {
        "clarification_stopped_early": True,
        "final_report": report.model_dump(),
        "final_report_markdown": report_to_markdown(report),
    }


def plan_search_node(state: ScoutState) -> Dict[str, Any]:
    """Generate a search plan with title variations, location, date range, and target count.

    Broadens the search automatically when retry_count increases (up to MAX_SEARCH_RETRIES = 2).
    """
    role = (state.get("role") or "").strip()
    location = (state.get("location") or "").strip()
    experience = (state.get("experience") or "").strip()
    work_type = (state.get("work_type") or "").strip()
    retry_count = min(int(state.get("retry_count") or 0), MAX_SEARCH_RETRIES)

    llm = _get_llm().with_structured_output(SearchPlanOutput)
    prompt_text = (
        f"Role: {role}\n"
        f"Location: {location}\n"
        f"Experience: {experience or 'Any'}\n"
        f"Work Type: {work_type or 'Any'}\n"
        f"Retry Attempt: {retry_count} of {MAX_SEARCH_RETRIES}"
    )

    plan_output: SearchPlanOutput = llm.invoke(
        [
            SystemMessage(content=SEARCH_PLAN_SYSTEM_PROMPT),
            HumanMessage(content=prompt_text),
        ]
    )

    # Ensure primary role is always included as a fallback
    variations = [v.strip() for v in plan_output.title_variations if v and v.strip()]
    if role and role not in variations:
        variations.insert(0, role)
    if not variations:
        variations = [role]

    broadened_loc = (plan_output.broadened_location or location).strip()

    # Broaden scope based on retry_count (0 = specific, 1 = broader titles/dates, 2 = widest)
    if retry_count == 0:
        selected_titles = variations[:2]
        selected_location = location
        date_range_days = 30
        target_count = DEFAULT_TARGET_POSTINGS
    elif retry_count == 1:
        selected_titles = variations[1:4] if len(variations) > 1 else variations
        selected_location = location
        date_range_days = 60
        target_count = DEFAULT_TARGET_POSTINGS
    else:
        selected_titles = variations[2:] if len(variations) > 2 else variations
        selected_location = broadened_loc
        date_range_days = 90
        target_count = DEFAULT_TARGET_POSTINGS

    explicit_country = (state.get("country") or "").strip().lower() or None
    country_code = infer_country_code(selected_location, explicit_country) or ""
    search_filters = {
        "date_range_days": date_range_days,
        "experience": experience or "Any",
        "work_type": work_type or "Any",
    }
    plan_summary = {
        "original_job_title": role,
        "title_variations": selected_titles,
        "location": selected_location,
        "country": country_code,
        "experience": experience or "Any",
        "work_type": work_type or "Any",
        "currency": state.get("currency") or "Auto",
        "search_filters": search_filters,
        "max_pages": 5,
        "results_per_page": 50,
        "rationale": plan_output.rationale or "Targeted search based on role and location.",
    }

    search_plan = [
        {
            "job_title": title,
            "location": selected_location,
            "country": country_code,
            "date_range_days": date_range_days,
            "max_pages": 5,
            "results_per_page": 50,
            "target_posting_count": target_count,
            "retry_level": retry_count,
            "rationale": plan_summary["rationale"],
        }
        for title in selected_titles
    ]

    return {
        "search_plan": search_plan,
        "plan_summary": plan_summary,
        "plan_approval_status": (
            "awaiting_approval"
            if (state.get("require_plan_approval") and retry_count == 0)
            else "approved"
        ),
        "plan_validation_error": None,
        "attempt_msg_start": len(state.get("messages") or []),
        "tool_call_count": 0,
    }


def route_after_plan(state: ScoutState) -> str:
    """Pause for human search-plan approval on initial search when require_plan_approval is enabled."""
    if (
        state.get("require_plan_approval", False)
        and int(state.get("retry_count") or 0) == 0
        and state.get("plan_approval_status") != "approved"
    ):
        return "approve_plan"
    return "fetch_agent"


def approve_plan_node(state: ScoutState) -> Dict[str, Any]:
    """Pause via interrupt() so the recruiter can approve, edit, or reject the search plan."""
    plan_summary = dict(state.get("plan_summary") or {})
    revisions = int(state.get("plan_revisions") or 0)

    decision = interrupt(
        {
            "type": "plan_approval",
            "plan_summary": plan_summary,
            "revisions": revisions,
            "max_revisions": MAX_PLAN_REVISIONS,
            "validation_error": state.get("plan_validation_error"),
        }
    )

    if isinstance(decision, str):
        action = decision.strip().lower()
        edits: Dict[str, Any] = {}
    elif isinstance(decision, dict):
        action = str(decision.get("action") or "approve").strip().lower()
        edits = dict(decision.get("edits") or {})
    else:
        action = "approve"
        edits = {}

    if action == "approve":
        return {
            "plan_approval_status": "approved",
            "plan_validation_error": None,
        }

    if action == "reject":
        return {
            "plan_approval_status": "rejected",
            "plan_validation_error": None,
        }

    if action == "edit":
        if revisions >= MAX_PLAN_REVISIONS:
            return {
                "plan_approval_status": "rejected",
                "plan_validation_error": f"Maximum plan revisions ({MAX_PLAN_REVISIONS}) reached.",
            }

        raw_titles = edits.get("title_variations", plan_summary.get("title_variations") or [])
        if isinstance(raw_titles, str):
            raw_titles = [t.strip() for t in raw_titles.split(",") if t.strip()]
        else:
            raw_titles = [str(t).strip() for t in raw_titles if str(t).strip()]

        candidate = {
            "title_variations": raw_titles,
            "location": str(edits.get("location", plan_summary.get("location") or "")).strip(),
            "experience": edits.get("experience", plan_summary.get("experience")),
            "work_type": edits.get("work_type", plan_summary.get("work_type")),
            "currency": edits.get("currency", plan_summary.get("currency")),
            "date_range_days": edits.get(
                "date_range_days",
                (plan_summary.get("search_filters") or {}).get("date_range_days", 30),
            ),
            "max_pages": edits.get("max_pages", plan_summary.get("max_pages", 5)),
            "results_per_page": edits.get("results_per_page", plan_summary.get("results_per_page", 50)),
        }

        try:
            validated = SearchPlanEditInput(**candidate)
        except ValidationError as exc:
            err_msg = exc.errors()[0].get("msg", "Invalid search plan edit.")
            return {
                "plan_approval_status": "awaiting_approval",
                "plan_validation_error": f"Invalid edit: {err_msg}",
            }

        explicit_country = (edits.get("country") or state.get("country") or "").strip().lower() or None
        country_code = infer_country_code(validated.location, explicit_country) or ""
        updated_summary = {
            **plan_summary,
            "title_variations": validated.title_variations,
            "location": validated.location,
            "country": country_code,
            "experience": validated.experience or "Any",
            "work_type": validated.work_type or "Any",
            "currency": validated.currency or "Auto",
            "search_filters": {
                "date_range_days": validated.date_range_days,
                "experience": validated.experience or "Any",
                "work_type": validated.work_type or "Any",
            },
            "max_pages": validated.max_pages,
            "results_per_page": validated.results_per_page,
        }
        updated_search_plan = [
            {
                "job_title": title,
                "location": validated.location,
                "country": country_code,
                "date_range_days": validated.date_range_days,
                "max_pages": validated.max_pages,
                "results_per_page": validated.results_per_page,
                "target_posting_count": DEFAULT_TARGET_POSTINGS,
                "retry_level": int(state.get("retry_count") or 0),
                "rationale": updated_summary.get("rationale", ""),
            }
            for title in validated.title_variations
        ]

        # Temporary search-plan edits apply to this run only (never saved to Store)
        return {
            "search_plan": updated_search_plan,
            "plan_summary": updated_summary,
            "location": validated.location,
            "experience": validated.experience,
            "work_type": validated.work_type,
            "currency": None if validated.currency in (None, "Auto", "") else validated.currency,
            "plan_revisions": revisions + 1,
            "plan_approval_status": "awaiting_approval",
            "plan_validation_error": None,
        }

    return {
        "plan_approval_status": "awaiting_approval",
        "plan_validation_error": f"Unsupported action '{action}'. Use approve, edit, or reject.",
    }


def route_after_approve_plan(state: ScoutState) -> str:
    """Route approved plans to fetch_agent, rejected to plan_rejected, edits back to approve_plan."""
    status = state.get("plan_approval_status")
    if status == "approved":
        return "fetch_agent"
    if status == "rejected":
        return "plan_rejected"
    return "approve_plan"


def plan_rejected_node(state: ScoutState) -> Dict[str, Any]:
    """Terminate gracefully when the recruiter rejects the search plan before API calls."""
    role = state.get("role") or "Target Role"
    location = state.get("location") or "Target Location"
    reason = state.get("plan_validation_error") or "Search plan was rejected by the recruiter prior to fetching jobs."

    report = TalentMarketReport(
        role=role,
        location=location,
        hiring_outlook="Hard to fill",
        hiring_outlook_reason=reason,
        summary="Job search was cancelled before calling Adzuna because the search plan was rejected.",
        demand_total_postings=0,
        salary=SalarySummary(currency=state.get("currency")),
        insights=[
            MarketInsight(
                title="Search cancelled at approval gate",
                detail=reason,
                confidence="Low",
                evidence_count=0,
            )
        ],
        recommendations=["Adjust your target role or search parameters and run a new search."],
        run_notes=RunNotes(
            retries_used=0,
            batches_processed=0,
            total_unique_postings=0,
            clarification_asked=bool(state.get("clarification_answers")),
            clarification_attempts=int(state.get("clarification_attempts") or 0),
            clarification_history=_build_clarification_history(state),
            data_limitations=[reason],
        ),
    )
    return {
        "plan_approval_status": "rejected",
        "final_report": report.model_dump(),
        "final_report_markdown": report_to_markdown(report),
    }


def route_after_dedup(state: ScoutState) -> str:
    """Retry a broader search if too few postings were found, up to MAX_SEARCH_RETRIES (2)."""
    postings = state.get("postings") or []
    retry_count = int(state.get("retry_count") or 0)

    if len(postings) < MIN_RELEVANT_POSTINGS and retry_count < MAX_SEARCH_RETRIES:
        return "retry_search"
    return "analyze"


def _already_called_signatures(messages: List[Any]) -> set:
    """Collect (tool_name, canonical_args_json) for previous tool calls to block repeats."""
    seen = set()
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                sig = (
                    tc.get("name", ""),
                    json.dumps(tc.get("args") or {}, sort_keys=True),
                )
                seen.add(sig)
    return seen


def fetch_agent_node(state: ScoutState) -> Dict[str, Any]:
    """Use Gemini bound with fetch_adzuna_jobs (@tool) to decide and interpret tool calls."""
    search_plan = state.get("search_plan") or []
    all_messages = list(state.get("messages") or [])
    msg_start = int(state.get("attempt_msg_start") or 0)
    attempt_messages = all_messages[msg_start:]
    errors = list(state.get("errors") or [])
    tool_call_count = int(state.get("tool_call_count") or 0)

    plan_prompt = HumanMessage(
        content=f"Execute this search plan (retry level {state.get('retry_count', 0)}): {json.dumps(search_plan)}"
    )
    convo = [SystemMessage(content=TOOL_FETCH_SYSTEM_PROMPT), plan_prompt, *attempt_messages]

    try:
        bound_llm = _get_llm().bind_tools([fetch_adzuna_jobs])
        ai_msg = bound_llm.invoke(convo)
    except Exception as exc:
        errors.append(f"Gemini tool-calling error: {exc}")
        return {
            "messages": [AIMessage(content="Tool-calling failed; proceeding with available postings.")],
            "errors": errors,
        }

    # Preserve compatibility when tests mock _get_llm() without configuring bind_tools()
    if not isinstance(ai_msg, AIMessage):
        fallback_postings = list(state.get("postings") or [])
        for query in search_plan:
            result = fetch_adzuna_jobs.invoke(
                {
                    "job_title": query.get("job_title") or (state.get("role") or ""),
                    "location": query.get("location") or (state.get("location") or ""),
                    "country": query.get("country") or (state.get("country") or ""),
                    "max_pages": 5,
                    "results_per_page": 50,
                }
            )
            fallback_postings.extend(result.get("jobs") or [])
            for err in result.get("errors") or []:
                if err not in errors:
                    errors.append(err)
        return {
            "postings": fallback_postings,
            "errors": errors,
            "messages": [AIMessage(content="Completed search plan.")],
        }

    # Validate tool_calls against AdzunaSearchInput and drop repeated/invalid calls
    raw_calls = list(getattr(ai_msg, "tool_calls", None) or [])
    if raw_calls:
        if tool_call_count >= MAX_TOOL_CALL_ITERATIONS:
            errors.append(f"Reached maximum tool execution guard ({MAX_TOOL_CALL_ITERATIONS}).")
            return {
                "messages": [AIMessage(content="Maximum tool execution iterations reached.")],
                "errors": errors,
            }

        seen_sigs = _already_called_signatures(attempt_messages)
        explicit_country = (state.get("country") or "").strip().lower()
        valid_calls = []
        for tc in raw_calls:
            args = dict(tc.get("args") or {})
            if explicit_country and not args.get("country"):
                args["country"] = explicit_country
                tc = {**tc, "args": args}
            sig = (tc.get("name", ""), json.dumps(args, sort_keys=True))
            if sig in seen_sigs:
                errors.append(f"Skipped repeated tool call for {args.get('job_title', '')}.")
                continue
            try:
                AdzunaSearchInput(**args)
                valid_calls.append(tc)
            except ValidationError as exc:
                errors.append(f"Invalid tool arguments rejected: {exc.errors()[0].get('msg', 'invalid args')}")

        if not valid_calls:
            return {
                "messages": [AIMessage(content="No valid new tool calls to execute.")],
                "errors": errors,
            }

        cleaned_ai = AIMessage(
            content=ai_msg.content or "",
            tool_calls=valid_calls,
            id=getattr(ai_msg, "id", None),
        )
        return {
            "messages": [cleaned_ai],
            "tool_call_count": tool_call_count + 1,
            "errors": errors,
        }

    return {
        "messages": [ai_msg],
        "errors": errors,
    }


def route_after_fetch_agent(state: ScoutState) -> str:
    """Route to ToolNode if the model emitted valid tool_calls within guard, else collect results."""
    messages = state.get("messages") or []
    if not messages:
        return "collect_results"
    last_msg = messages[-1]
    tool_call_count = int(state.get("tool_call_count") or 0)
    if (
        isinstance(last_msg, AIMessage)
        and getattr(last_msg, "tool_calls", None)
        and tool_call_count <= MAX_TOOL_CALL_ITERATIONS
    ):
        return "tools"
    return "collect_results"


def collect_tool_results_node(state: ScoutState) -> Dict[str, Any]:
    """Extract job postings and errors from ToolMessages returned in the current attempt."""
    all_messages = list(state.get("messages") or [])
    msg_start = int(state.get("attempt_msg_start") or 0)
    messages = all_messages[msg_start:]
    existing_postings = list(state.get("postings") or [])
    existing_errors = list(state.get("errors") or [])

    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        content = msg.content
        payload: Optional[Dict[str, Any]] = None
        if isinstance(content, dict):
            payload = content
        elif isinstance(content, str):
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    payload = parsed
            except ValueError:
                err_msg = f"Malformed tool response ignored: {content[:120]}"
                if err_msg not in existing_errors:
                    existing_errors.append(err_msg)
                continue

        if payload is not None:
            jobs = payload.get("jobs")
            if isinstance(jobs, list):
                existing_postings.extend(j for j in jobs if isinstance(j, dict))
            for err in payload.get("errors") or []:
                if err not in existing_errors:
                    existing_errors.append(err)

    return {
        "postings": existing_postings,
        "errors": existing_errors,
    }


def deduplicate_node(state: ScoutState) -> Dict[str, Any]:
    """Deduplicate accumulated postings by ID and (title, company, location)."""
    unique = deduplicate_postings(state.get("postings") or [])
    return {"postings": unique}


def increment_retry_node(state: ScoutState) -> Dict[str, Any]:
    """Increment retry_count before looping back to plan_search."""
    current = int(state.get("retry_count") or 0)
    return {"retry_count": current + 1}


def prepare_analysis_node(state: ScoutState) -> Dict[str, Any]:
    """Compute deterministic demand & salary metrics before dispatching parallel batches."""
    postings = state.get("postings") or []
    demand = compute_demand_metrics(postings)
    salary = compute_salary_metrics(postings, default_currency=state.get("currency"))
    return {
        "analysis": {
            "demand": demand,
            "salary": salary,
            "unique_postings_count": len(postings),
        }
    }


def dispatch_batches(state: ScoutState):
    """Fan out postings in batches of 50 using LangGraph Send API."""
    postings = state.get("postings") or []
    if not postings:
        return "merge_analysis"

    sends: List[Send] = []
    for batch_idx, start in enumerate(range(0, len(postings), DEFAULT_BATCH_SIZE)):
        batch = postings[start : start + DEFAULT_BATCH_SIZE]
        sends.append(
            Send(
                "analyze_batch",
                {
                    "batch": batch,
                    "batch_index": batch_idx,
                },
            )
        )
    return sends


def analyze_batch_node(batch_state: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze one batch of up to 50 postings with concurrency limits, retries, and regex fallback."""
    batch = batch_state.get("batch") or []
    batch_index = int(batch_state.get("batch_index") or 0)

    payload_items = []
    for offset, job in enumerate(batch):
        pid = str(job.get("id") or f"b{batch_index}_{offset}").strip()
        payload_items.append(
            {
                "posting_id": pid,
                "title": str(job.get("title") or "")[:140],
                "description": str(job.get("description") or "")[:600],
            }
        )

    llm_items_by_id: Dict[str, Any] = {}
    used_fallback = False
    llm_succeeded = False
    batch_error: Optional[str] = None

    with _BATCH_SEMAPHORE:
        for attempt in range(MAX_BATCH_LLM_RETRIES + 1):
            try:
                llm = _get_llm().with_structured_output(BatchSkillExtractionOutput)
                result = llm.invoke(
                    [
                        SystemMessage(content=BATCH_SKILLS_SYSTEM_PROMPT),
                        HumanMessage(content=json.dumps(payload_items)),
                    ]
                )
                if isinstance(result, BatchSkillExtractionOutput):
                    for item in result.items:
                        llm_items_by_id[str(item.posting_id).strip()] = item
                    llm_succeeded = True
                    break
                # Compatibility with unconfigured MagicMock in earlier phase tests
                used_fallback = True
                break
            except Exception as exc:
                batch_error = f"Batch {batch_index} LLM attempt {attempt + 1} failed: {exc}"
                if attempt < MAX_BATCH_LLM_RETRIES:
                    time.sleep(0.05 * (attempt + 1))
                else:
                    used_fallback = True

    posting_skills: Dict[str, List[str]] = {}
    experience_signals: List[str] = []

    for offset, job in enumerate(batch):
        pid = str(job.get("id") or f"b{batch_index}_{offset}").strip()
        text = f"{job.get('title') or ''} {job.get('description') or ''}"
        # Set guarantees each canonical skill is counted at most once per posting
        skill_set = set(_extract_skills_from_text(text))

        llm_item = llm_items_by_id.get(pid)
        if llm_item is not None:
            for raw_skill in llm_item.skills:
                canonical = normalize_skill(raw_skill)
                if canonical:
                    skill_set.add(canonical)
            for sig in llm_item.experience_signals:
                cleaned_sig = str(sig).strip()
                if cleaned_sig:
                    experience_signals.append(cleaned_sig)

        posting_skills[pid] = sorted(skill_set)

    return {
        "batch_results": [
            {
                "batch_index": batch_index,
                "posting_count": len(batch),
                "posting_skills": posting_skills,
                "experience_signals": experience_signals,
                "llm_succeeded": llm_succeeded,
                "used_fallback": used_fallback,
                "error": batch_error if used_fallback and batch_error else None,
            }
        ]
    }


def merge_analysis_node(state: ScoutState) -> Dict[str, Any]:
    """Deterministically merge all parallel Send batch results into final market analysis."""
    postings = state.get("postings") or []
    total = len(postings)
    existing_analysis = dict(state.get("analysis") or {})
    errors = list(state.get("errors") or [])

    batch_results = sorted(
        list(state.get("batch_results") or []),
        key=lambda b: int(b.get("batch_index") or 0),
    )

    seen_posting_ids = set()
    skill_counts: Counter = Counter()
    exp_counts: Counter = Counter()
    successful_llm_batches = 0
    failed_llm_batches = 0

    for br in batch_results:
        if br.get("llm_succeeded"):
            successful_llm_batches += 1
        elif br.get("error"):
            failed_llm_batches += 1
            if br["error"] not in errors:
                errors.append(br["error"])

        for pid, skills in (br.get("posting_skills") or {}).items():
            if pid in seen_posting_ids:
                continue
            seen_posting_ids.add(pid)
            for skill in set(skills):
                skill_counts[skill] += 1

        for sig in br.get("experience_signals") or []:
            exp_counts[sig] += 1

    top_skills = [
        {
            "skill": skill,
            "count": count,
            "percentage": round((count / total) * 100.0, 1) if total > 0 else 0.0,
        }
        for skill, count in skill_counts.most_common(20)
    ]

    existing_analysis["skills"] = {
        "batches_processed": len(batch_results),
        "batch_size": DEFAULT_BATCH_SIZE,
        "successful_llm_batches": successful_llm_batches,
        "failed_llm_batches": failed_llm_batches,
        "top_skills": top_skills,
        "experience_signals": [
            {"signal": s, "count": c} for s, c in exp_counts.most_common(10)
        ],
    }

    return {
        "analysis": existing_analysis,
        "errors": errors,
    }


def _format_salary_band(salary_data: Dict[str, Any], currency: Optional[str]) -> str:
    """Format an evidence-backed salary band from disclosed postings, never inventing figures."""
    low = salary_data.get("middle_50_low")
    high = salary_data.get("middle_50_high")
    if low is None or high is None:
        return "Not disclosed in retrieved postings"
    prefix = f"{currency} " if currency else ""
    return f"{prefix}{low:,.0f} - {prefix}{high:,.0f} (annualized middle 50%)"


def generate_report_node(state: ScoutState) -> Dict[str, Any]:
    """Build a Pydantic-validated JSON report and formatted Markdown report."""
    role = state.get("role") or "Target Role"
    location = state.get("location") or "Target Location"
    analysis = state.get("analysis") or {}
    demand = analysis.get("demand") or {}
    salary_data = analysis.get("salary") or {}
    skills_data = analysis.get("skills") or {}
    currency = state.get("currency") or salary_data.get("currency")
    errors = list(state.get("errors") or [])

    total_postings = int(demand.get("total_postings") or 0)
    disclosed_count = int(salary_data.get("disclosed_count") or 0)
    missing_salary_count = int(salary_data.get("missing_salary_count") or 0)
    records_used_count = int(salary_data.get("records_used_count") or 0)
    disclosure_pct = float(salary_data.get("salary_disclosure_pct") or 0.0)
    top_skills_raw = skills_data.get("top_skills") or []

    data_limitations: List[str] = []
    if total_postings == 0:
        data_limitations.append("No matching job postings were found after search retries.")
    elif missing_salary_count > 0:
        data_limitations.append(
            f"{missing_salary_count} of {total_postings} postings did not disclose salary."
        )
    for note in salary_data.get("conversion_notes") or []:
        if note not in data_limitations:
            data_limitations.append(note)

    # Generate narrative with Gemini, with safe fallback if 0 postings or API error
    narrative: ReportNarrativeOutput
    if total_postings == 0:
        narrative = ReportNarrativeOutput(
            hiring_outlook="Hard to fill",
            hiring_outlook_reason=(
                f"0 matching postings were retrieved for {role} in {location} "
                f"after {int(state.get('retry_count') or 0)} broadening retries."
            ),
            summary=(
                f"No active job postings were retrieved for {role} in {location} "
                f"after {int(state.get('retry_count') or 0)} broadening retries."
            ),
            insights=[
                MarketInsight(
                    title="Insufficient market listings retrieved",
                    detail="Adzuna returned 0 matching postings for the tested queries.",
                    confidence="Low",
                    evidence_count=0,
                )
            ],
            recommendations=[
                "Verify Adzuna API credentials and broaden the target location or job title."
            ],
        )
    else:
        metrics_summary = (
            f"Role: {role}\nLocation: {location}\n"
            f"Total Unique Postings: {total_postings}\n"
            f"Salary Disclosure: {disclosure_pct}% ({disclosed_count} disclosed, {records_used_count} annual records used)\n"
            f"Median Annual Salary: {salary_data.get('median_salary')}\n"
            f"Middle 50%: {salary_data.get('middle_50_low')} - {salary_data.get('middle_50_high')}\n"
            f"Top Skills: {top_skills_raw[:10]}\n"
            f"Top Companies: {demand.get('top_companies', [])[:5]}"
        )
        try:
            llm = _get_llm().with_structured_output(ReportNarrativeOutput)
            narrative = llm.invoke(
                [
                    SystemMessage(content=REPORT_SYSTEM_PROMPT),
                    HumanMessage(content=metrics_summary),
                ]
            )
        except Exception as exc:
            errors.append(f"Report narrative LLM fallback used: {exc}")
            outlook = "Favourable" if total_postings >= 100 else (
                "Competitive" if total_postings >= 25 else "Hard to fill"
            )
            top_skill_name = top_skills_raw[0]["skill"] if top_skills_raw else "specialized skills"
            narrative = ReportNarrativeOutput(
                hiring_outlook=outlook,
                hiring_outlook_reason=(
                    f"Based on {total_postings} unique postings, {disclosure_pct}% salary disclosure, "
                    f"and demand led by {top_skill_name}."
                ),
                summary=f"Analyzed {total_postings} unique postings for {role} in {location}.",
                insights=[
                    MarketInsight(
                        title="Market Volume Observed",
                        detail=f"Found {total_postings} active postings across {len(demand.get('top_companies', []))} top companies.",
                        confidence="High" if total_postings >= 50 else "Medium",
                        evidence_count=total_postings,
                    )
                ],
                recommendations=[
                    "Benchmark compensation against the disclosed middle 50% range."
                ],
            )

    lead_skills = [item["skill"] for item in top_skills_raw[:5]]
    top_skill_count = int(top_skills_raw[0]["count"]) if top_skills_raw else 0
    top_skill_name = top_skills_raw[0]["skill"] if top_skills_raw else "specialized skills"
    outlook_reason = (narrative.hiring_outlook_reason or "").strip() or (
        f"Based on {total_postings} unique postings, {disclosure_pct}% salary disclosure, "
        f"and demand led by {top_skill_name}."
    )
    rec_confidence = "High" if total_postings >= 50 else ("Medium" if total_postings >= 15 else "Low")
    structured_rec = StructuredRecommendation(
        suggested_job_title=role,
        recommended_salary_band=_format_salary_band(salary_data, currency),
        lead_skills=lead_skills,
        action_items=list(narrative.recommendations),
        explanation=outlook_reason,
        evidence_counts={
            "postings_analyzed": total_postings,
            "salary_records_used": records_used_count,
            "top_skill_postings": top_skill_count,
        },
        confidence=rec_confidence,
    )

    recency_raw = demand.get("recency")
    recency_obj = RecencySummary(**recency_raw) if isinstance(recency_raw, dict) else None
    history = _build_clarification_history(state)

    report = TalentMarketReport(
        role=role,
        location=location,
        hiring_outlook=narrative.hiring_outlook,
        hiring_outlook_reason=outlook_reason,
        summary=narrative.summary,
        demand_total_postings=total_postings,
        recency=recency_obj,
        salary=SalarySummary(
            currency=currency,
            disclosed_count=disclosed_count,
            missing_salary_count=missing_salary_count,
            records_used_count=records_used_count,
            excluded_unknown_period_count=int(salary_data.get("excluded_unknown_period_count") or 0),
            excluded_other_currency_count=int(salary_data.get("excluded_other_currency_count") or 0),
            salary_disclosure_pct=disclosure_pct,
            median_salary=salary_data.get("median_salary"),
            middle_50_low=salary_data.get("middle_50_low"),
            middle_50_high=salary_data.get("middle_50_high"),
            min_salary=salary_data.get("min_salary"),
            max_salary=salary_data.get("max_salary"),
            period_breakdown=salary_data.get("period_breakdown") or {},
        ),
        top_skills=[
            SkillDemandItem(**item) for item in top_skills_raw
        ],
        top_companies=demand.get("top_companies") or [],
        insights=narrative.insights,
        recommendations=narrative.recommendations,
        structured_recommendations=structured_rec,
        run_notes=RunNotes(
            retries_used=min(int(state.get("retry_count") or 0), MAX_SEARCH_RETRIES),
            batches_processed=int(skills_data.get("batches_processed") or 0),
            total_unique_postings=total_postings,
            clarification_asked=bool(history),
            clarification_attempts=int(state.get("clarification_attempts") or 0),
            clarification_stopped_early=bool(state.get("clarification_stopped_early") or False),
            clarification_history=history,
            errors=errors,
            data_limitations=data_limitations,
        ),
    )

    return {
        "final_report": report.model_dump(),
        "final_report_markdown": report_to_markdown(report),
        "errors": errors,
    }
