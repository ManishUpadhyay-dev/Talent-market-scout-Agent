"""CLI entry point for running and testing the Talent Market Scout Agent."""

import argparse
import json
import os
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from dotenv import load_dotenv
from langgraph.types import Command

from agent.graph import build_graph


def _check_credentials() -> Optional[str]:
    """Verify required API keys are present in .env without ever printing them."""
    load_dotenv()
    missing = [
        name
        for name in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY")
        if not os.getenv(name, "").strip()
    ]
    if missing:
        return (
            f"Missing environment variable(s): {', '.join(missing)}. "
            "Please add them to your .env file before running a live search."
        )
    return None


def build_cli_initial_state(
    user_request: str,
    recruiter_id: str = "cli_recruiter",
    require_plan_approval: bool = True,
    memory_enabled: bool = True,
) -> Dict[str, Any]:
    """Construct the initial ScoutState dictionary for a CLI run."""
    return {
        "user_request": user_request.strip(),
        "recruiter_id": recruiter_id,
        "memory_enabled": memory_enabled,
        "applied_preferences": {},
        "role": None,
        "location": None,
        "country": None,
        "experience": None,
        "work_type": None,
        "currency": None,
        "clarification_needed": False,
        "clarification_questions": [],
        "clarification_answers": [],
        "clarification_attempts": 0,
        "clarification_stopped_early": False,
        "require_plan_approval": require_plan_approval,
        "search_plan": [],
        "plan_summary": None,
        "plan_approval_status": "pending",
        "plan_revisions": 0,
        "plan_validation_error": None,
        "messages": [],
        "tool_call_count": 0,
        "postings": [],
        "retry_count": 0,
        "batch_results": [],
        "analysis": None,
        "final_report": None,
        "final_report_markdown": None,
        "errors": [],
    }


def _prompt_plan_decision(
    payload: Dict[str, Any],
    input_fn: Callable[[str], str] = input,
) -> Dict[str, Any]:
    """Display the proposed search plan in the terminal and collect approve/edit/reject."""
    summary = payload.get("plan_summary") or {}
    print("\n" + "=" * 60)
    print(
        f"SEARCH PLAN APPROVAL (Revisions: {payload.get('revisions', 0)} / {payload.get('max_revisions', 3)})"
    )
    print(f"  Original Title : {summary.get('original_job_title')}")
    print(f"  Variations     : {', '.join(summary.get('title_variations') or [])}")
    print(f"  Location       : {summary.get('location')} ({summary.get('country')})")
    print(f"  Experience     : {summary.get('experience')}")
    print(f"  Work Type      : {summary.get('work_type')}")
    print(f"  Currency       : {summary.get('currency')}")
    print(f"  Filters        : {summary.get('search_filters')}")
    print(f"  Pages x Size   : {summary.get('max_pages')} x {summary.get('results_per_page')}")
    print(f"  Strategy       : {summary.get('rationale')}")
    if payload.get("validation_error"):
        print(f"  [Validation Error]: {payload['validation_error']}")
    print("=" * 60)

    choice = input_fn("Choose action [approve / edit / reject] (default: approve): ").strip().lower()
    if choice in ("", "a", "approve"):
        return {"action": "approve"}
    if choice in ("r", "reject"):
        return {"action": "reject"}
    if choice in ("e", "edit"):
        new_titles = input_fn(
            f"Title variations comma-separated [{', '.join(summary.get('title_variations') or [])}]: "
        ).strip()
        new_loc = input_fn(f"Location [{summary.get('location') or ''}]: ").strip()
        new_cur = input_fn(f"Currency [{summary.get('currency') or 'Auto'}]: ").strip()
        edits: Dict[str, Any] = {}
        if new_titles:
            edits["title_variations"] = new_titles
        if new_loc:
            edits["location"] = new_loc
        if new_cur:
            edits["currency"] = new_cur
        return {"action": "edit", "edits": edits}
    return {"action": choice}


def run_cli_session(
    user_request: str,
    output_format: str = "markdown",
    recruiter_id: str = "cli_recruiter",
    require_plan_approval: bool = True,
    input_fn: Callable[[str], str] = input,
    graph: Any = None,
    save_output: bool = True,
) -> Dict[str, Any]:
    """Execute a full CLI session handling clarification and search-plan approval interrupts."""
    active_graph = graph if graph is not None else build_graph()
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    state_input: Any = build_cli_initial_state(
        user_request=user_request,
        recruiter_id=recruiter_id,
        require_plan_approval=require_plan_approval,
    )

    while True:
        result = active_graph.invoke(state_input, config=config)
        if "__interrupt__" not in result or not result["__interrupt__"]:
            break

        payload = result["__interrupt__"][0].value
        if isinstance(payload, dict) and payload.get("type") == "plan_approval":
            resume_value = _prompt_plan_decision(payload, input_fn=input_fn)
        else:
            questions = (payload or {}).get("questions") or [
                "Could you clarify the target role and location?"
            ]
            print("\nClarification needed:")
            for idx, q in enumerate(questions, start=1):
                print(f"  {idx}. {q}")
            answer = input_fn("Your answer: ").strip()
            resume_value = answer

        state_input = Command(resume=resume_value)

    report_dict = result.get("final_report") or {}
    report_md = result.get("final_report_markdown") or ""

    if save_output and report_dict:
        out_dir = Path(__file__).resolve().with_name("output")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"report_{thread_id}.json").write_text(
            json.dumps(report_dict, indent=2), encoding="utf-8"
        )
        (out_dir / f"report_{thread_id}.md").write_text(report_md, encoding="utf-8")

    print("\n" + "-" * 60)
    if output_format == "json":
        print(json.dumps(report_dict, indent=2))
    else:
        print(report_md)

    return result


def main() -> None:
    """Parse CLI arguments and launch the Talent Market Scout Agent."""
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("--request", "-r", type=str, default="", help="Hiring request text")
    parser.add_argument(
        "--format",
        "-f",
        choices=["markdown", "json"],
        default="markdown",
        help="Output format (markdown or json)",
    )
    parser.add_argument("--recruiter-id", type=str, default="cli_recruiter", help="Recruiter profile ID")
    parser.add_argument(
        "--no-approval",
        action="store_true",
        help="Skip the interactive search-plan approval pause",
    )
    args = parser.parse_args()

    cred_error = _check_credentials()
    if cred_error:
        print(f"Configuration Error: {cred_error}")
        return

    req_text = args.request.strip()
    if not req_text:
        req_text = input("Enter your hiring request (e.g., 'Data Analyst in Bangalore, INR'): ").strip()
    if not req_text:
        print("Error: Hiring request cannot be empty.")
        return

    try:
        run_cli_session(
            user_request=req_text,
            output_format=args.format,
            recruiter_id=args.recruiter_id,
            require_plan_approval=not args.no_approval,
        )
    except Exception as exc:
        print(f"Execution failed: {exc}")


if __name__ == "__main__":
    main()
