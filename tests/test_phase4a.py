"""Phase 4A tests: LangGraph InMemoryStore long-term recruiter preference memory."""

import os
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage
from langgraph.types import Command

from agent.graph import build_graph
from agent.memory_store import (
    clear_recruiter_preferences,
    create_store,
    get_recruiter_preferences,
    sanitize_preferences,
    save_recruiter_preferences,
)
from schemas.report import (
    BatchSkillExtractionOutput,
    MarketInsight,
    ParsedRequest,
    ReportNarrativeOutput,
    SearchPlanOutput,
)


def _base_state(user_request: str, recruiter_id: str = "rec_1", memory_enabled: bool = True, **overrides) -> dict:
    state = {
        "user_request": user_request,
        "recruiter_id": recruiter_id,
        "memory_enabled": memory_enabled,
        "applied_preferences": {},
        "role": None,
        "location": None,
        "experience": None,
        "work_type": None,
        "currency": None,
        "clarification_needed": False,
        "clarification_questions": [],
        "clarification_answers": [],
        "clarification_attempts": 0,
        "clarification_stopped_early": False,
        "search_plan": [],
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
    state.update(overrides)
    return state


def test_store_save_retrieve_update_clear_and_no_secrets():
    store = create_store()
    save_recruiter_preferences(
        store,
        "rec_alice",
        {
            "preferred_currency": "INR",
            "default_location": "Bangalore",
            "preferred_work_type": "Hybrid",
            "preferred_experience": "Senior",
            "GOOGLE_API_KEY": "secret-should-never-be-saved",
            "ADZUNA_APP_KEY": "secret-2",
            "password": "123",
        },
    )

    prefs = get_recruiter_preferences(store, "rec_alice")
    assert prefs == {
        "preferred_currency": "INR",
        "default_location": "Bangalore",
        "preferred_work_type": "Hybrid",
        "preferred_experience": "Senior",
    }
    # Verify raw stored item also contains zero secrets
    raw_item = store.get(("recruiters", "rec_alice"), "preferences")
    assert "GOOGLE_API_KEY" not in raw_item.value
    assert "ADZUNA_APP_KEY" not in raw_item.value
    assert "password" not in raw_item.value

    # Different recruiter is isolated
    save_recruiter_preferences(store, "rec_bob", {"preferred_currency": "USD", "default_location": "Austin"})
    assert get_recruiter_preferences(store, "rec_bob")["preferred_currency"] == "USD"
    assert get_recruiter_preferences(store, "rec_alice")["preferred_currency"] == "INR"

    # Update one field preserves others
    save_recruiter_preferences(store, "rec_alice", {"preferred_work_type": "Remote"})
    updated = get_recruiter_preferences(store, "rec_alice")
    assert updated["preferred_work_type"] == "Remote"
    assert updated["default_location"] == "Bangalore"

    # Clear
    clear_recruiter_preferences(store, "rec_alice")
    assert get_recruiter_preferences(store, "rec_alice") == {
        "preferred_currency": None,
        "default_location": None,
        "preferred_work_type": None,
        "preferred_experience": None,
    }


def test_store_across_two_threads_override_disabled_and_memorysaver():
    store = create_store()
    graph = build_graph(store=store)

    parsed_mock = MagicMock()
    parsed_mock.invoke.side_effect = [
        # Thread 1: explicit Bangalore, INR, Full-time, Mid-level
        ParsedRequest(
            role="Data Analyst",
            location="Bangalore",
            experience="Mid-level",
            work_type="Full-time",
            currency="INR",
            clarification_needed=False,
        ),
        # Thread 2: only role given -> recalls Bangalore, INR, Full-time, Mid-level from Store
        ParsedRequest(
            role="Backend Engineer",
            location=None,
            experience=None,
            work_type=None,
            currency=None,
            clarification_needed=False,
        ),
        # Thread 3: explicit London, GBP overrides stored Bangalore, INR
        ParsedRequest(
            role="Product Manager",
            location="London",
            currency="GBP",
            clarification_needed=False,
        ),
        # Thread 4: memory_enabled=False, missing location -> pauses for clarification (MemorySaver)
        ParsedRequest(
            role="Data Scientist",
            location=None,
            clarification_needed=True,
            clarification_questions=["Which city?"],
        ),
        # Thread 4 resume: explicit Austin
        ParsedRequest(
            role="Data Scientist",
            location="Austin",
            clarification_needed=False,
        ),
    ]
    plan_mock = MagicMock()
    plan_mock.invoke.return_value = SearchPlanOutput(title_variations=["Role"], broadened_location="Country")
    batch_mock = MagicMock()
    batch_mock.invoke.return_value = BatchSkillExtractionOutput(items=[])
    report_mock = MagicMock()
    report_mock.invoke.return_value = ReportNarrativeOutput(
        hiring_outlook="Competitive",
        hiring_outlook_reason="20 postings found.",
        summary="Summary.",
        insights=[MarketInsight(title="Demand", detail="20 postings", confidence="Medium", evidence_count=20)],
        recommendations=["Lead with SQL."],
    )
    bound_mock = MagicMock()
    bound_mock.invoke.side_effect = [
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "fetch_adzuna_jobs", "args": {"job_title": "Data Analyst", "location": "Bangalore"}}]),
        AIMessage(content="Done.", tool_calls=[]),
        AIMessage(content="", tool_calls=[{"id": "c2", "name": "fetch_adzuna_jobs", "args": {"job_title": "Backend Engineer", "location": "Bangalore"}}]),
        AIMessage(content="Done.", tool_calls=[]),
        AIMessage(content="", tool_calls=[{"id": "c3", "name": "fetch_adzuna_jobs", "args": {"job_title": "Product Manager", "location": "London"}}]),
        AIMessage(content="Done.", tool_calls=[]),
        AIMessage(content="", tool_calls=[{"id": "c4", "name": "fetch_adzuna_jobs", "args": {"job_title": "Data Scientist", "location": "Austin"}}]),
        AIMessage(content="Done.", tool_calls=[]),
    ]

    mock_llm = MagicMock()
    mock_llm.with_structured_output.side_effect = lambda s: (
        parsed_mock if s is ParsedRequest else (
            plan_mock if s is SearchPlanOutput else (
                batch_mock if s is BatchSkillExtractionOutput else report_mock
            )
        )
    )
    mock_llm.bind_tools.return_value = bound_mock

    adzuna_resp = MagicMock()
    adzuna_resp.raise_for_status.return_value = None
    adzuna_resp.json.return_value = {
        "count": 20,
        "results": [
            {"id": f"m{i}", "title": "Role", "company": {"display_name": f"Co {i}"}, "location": {"display_name": "City"}, "description": "Python"}
            for i in range(20)
        ],
    }

    with patch("agent.nodes._get_llm", return_value=mock_llm), \
         patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}), \
         patch("tools.jobs_api.requests.get", return_value=adzuna_resp):

        # Thread 1: saves Bangalore + INR
        r1 = graph.invoke(_base_state("Data Analyst in Bangalore, INR", recruiter_id="rec_1"), config={"configurable": {"thread_id": "t1"}})
        assert r1["location"] == "Bangalore"
        assert r1["currency"] == "INR"

        # Thread 2: missing location & currency -> recalled from Store!
        r2 = graph.invoke(_base_state("Backend Engineer", recruiter_id="rec_1"), config={"configurable": {"thread_id": "t2"}})
        assert r2["location"] == "Bangalore"
        assert r2["currency"] == "INR"
        assert r2["applied_preferences"]["default_location"] == "Bangalore"
        assert r2["applied_preferences"]["preferred_currency"] == "INR"

        # Thread 3: explicit London + GBP overrides Store
        r3 = graph.invoke(_base_state("Product Manager in London, GBP", recruiter_id="rec_1"), config={"configurable": {"thread_id": "t3"}})
        assert r3["location"] == "London"
        assert r3["currency"] == "GBP"
        assert "default_location" not in r3["applied_preferences"]

        # Thread 4: memory_enabled=False -> does NOT use Store, pauses via MemorySaver & resumes
        paused = graph.invoke(
            _base_state("Data Scientist", recruiter_id="rec_1", memory_enabled=False),
            config={"configurable": {"thread_id": "t4"}},
        )
        assert "__interrupt__" in paused
        r4 = graph.invoke(Command(resume="Austin"), config={"configurable": {"thread_id": "t4"}})
        assert r4["location"] == "Austin"
        assert r4["applied_preferences"] == {}


def test_missing_job_title_never_assumed_from_memory():
    store = create_store()
    save_recruiter_preferences(store, "rec_1", {"default_location": "Bangalore", "preferred_currency": "INR"})
    graph = build_graph(store=store)

    parsed_mock = MagicMock()
    parsed_mock.invoke.return_value = ParsedRequest(
        role=None, location=None, clarification_needed=True, clarification_questions=["What role?"]
    )
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = parsed_mock

    with patch("agent.nodes._get_llm", return_value=mock_llm):
        paused = graph.invoke(_base_state("Looking to hire", recruiter_id="rec_1"), config={"configurable": {"thread_id": "t-no-role"}})
    assert "__interrupt__" in paused
