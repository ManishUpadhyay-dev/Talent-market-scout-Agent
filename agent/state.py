"""Shared LangGraph state schema (ScoutState) for the Talent Market Scout Agent."""

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class ScoutState(TypedDict):
    """Typed state passed between all nodes in the LangGraph StateGraph.

    Every node reads from this dictionary and returns only the fields it updates.
    """

    # --- Input & Extracted Hiring Requirements ---
    user_request: str
    strict_validation: bool
    recruiter_id: str
    memory_enabled: bool
    applied_preferences: Dict[str, str]
    role: Optional[str]
    location: Optional[str]
    country: Optional[str]
    experience: Optional[str]
    work_type: Optional[str]
    currency: Optional[str]

    # --- Human-in-the-Loop Clarification (interrupt / Command(resume=...)) ---
    clarification_needed: bool
    clarification_questions: List[str]
    clarification_answers: List[str]
    clarification_attempts: int
    clarification_stopped_early: bool

    # --- Job Search & Retry Control ---
    require_plan_approval: bool
    search_plan: List[Dict[str, Any]]
    plan_summary: Optional[Dict[str, Any]]
    plan_approval_status: str
    plan_revisions: int
    plan_validation_error: Optional[str]
    messages: Annotated[List[AnyMessage], add_messages]
    attempt_msg_start: int
    tool_call_count: int
    postings: List[Dict[str, Any]]
    retry_count: int

    # --- Market Analysis & Final Outputs ---
    batch_results: Annotated[List[Dict[str, Any]], operator.add]
    analysis: Optional[Dict[str, Any]]
    final_report: Optional[Dict[str, Any]]
    final_report_markdown: Optional[str]

    # --- Error & Data Quality Tracking ---
    errors: List[str]
