"""Phase 3B tests: parallel Send API batch skill analysis, reducers, fallbacks, and full graph."""

import operator
import os
import time
from typing import get_type_hints
from unittest.mock import MagicMock, patch

import requests
from langchain_core.messages import AIMessage
from langgraph.types import Send

from agent.graph import build_graph
from agent.nodes import (
    analyze_batch_node,
    dispatch_batches,
    merge_analysis_node,
    prepare_analysis_node,
)
from agent.state import ScoutState
from schemas.report import (
    BatchSkillExtractionOutput,
    MarketInsight,
    ParsedRequest,
    PostingSkillExtraction,
    ReportNarrativeOutput,
    SearchPlanOutput,
)


def _base_state(postings=None) -> dict:
    return {
        "user_request": "Software Engineer, Austin, Texas",
        "role": "Software Engineer",
        "location": "Austin, Texas",
        "experience": "Senior",
        "work_type": "Full-time",
        "currency": "USD",
        "clarification_needed": False,
        "clarification_questions": [],
        "clarification_answers": [],
        "clarification_attempts": 0,
        "clarification_stopped_early": False,
        "search_plan": [],
        "messages": [],
        "tool_call_count": 0,
        "postings": postings or [],
        "retry_count": 0,
        "batch_results": [],
        "analysis": None,
        "final_report": None,
        "final_report_markdown": None,
        "errors": [],
    }


def _make_postings(n: int) -> list:
    return [
        {
            "id": f"p{i}",
            "title": f"Software Engineer {i}",
            "company": f"Company {i % 10}",
            "location": "Austin, Texas",
            "description": "Python and PostgreSQL required." if i % 2 == 0 else "Java and Docker required.",
            "salary_min": 120000,
            "salary_max": 160000,
        }
        for i in range(n)
    ]


def test_batch_results_reducer_metadata():
    hints = get_type_hints(ScoutState, include_extras=True)
    meta = getattr(hints["batch_results"], "__metadata__", ())
    assert operator.add in meta


def test_dispatch_batches_for_50_200_268_postings():
    assert dispatch_batches(_base_state([])) == "merge_analysis"

    sends_50 = dispatch_batches(_base_state(_make_postings(50)))
    assert len(sends_50) == 1
    assert all(isinstance(s, Send) and s.node == "analyze_batch" for s in sends_50)

    sends_200 = dispatch_batches(_base_state(_make_postings(200)))
    assert len(sends_200) == 4

    sends_268 = dispatch_batches(_base_state(_make_postings(268)))
    assert len(sends_268) == 6
    assert len(sends_268[-1].arg["batch"]) == 18


def test_structured_batch_extraction_and_duplicate_skill_prevention():
    batch = [
        {"id": "p0", "title": "Backend Eng", "description": "Use Postgres and PostgreSQL"},
        {"id": "p1", "title": "Cloud Eng", "description": "Use Kubernetes"},
    ]
    llm_out = BatchSkillExtractionOutput(
        items=[
            PostingSkillExtraction(
                posting_id="p0",
                skills=["Postgres", "PostgreSQL", "Python", "Python"],
                experience_signals=["Senior"],
            ),
            PostingSkillExtraction(
                posting_id="p1",
                skills=["k8s", "Kubernetes", "Terraform"],
                experience_signals=["Mid-level"],
            ),
        ]
    )
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = llm_out
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured

    with patch("agent.nodes._get_llm", return_value=mock_llm):
        res = analyze_batch_node({"batch": batch, "batch_index": 0})

    br = res["batch_results"][0]
    assert br["llm_succeeded"] is True
    assert br["posting_skills"]["p0"] == ["PostgreSQL", "Python"]
    assert br["posting_skills"]["p1"] == ["Kubernetes", "Terraform"]

    # Merge and verify exact evidence counts (each skill counted once per posting)
    state = _base_state(batch)
    state["analysis"] = {"demand": {"total_postings": 2}, "salary": {}}
    state["batch_results"] = [br]
    merged = merge_analysis_node(state)
    skills_map = {s["skill"]: s["count"] for s in merged["analysis"]["skills"]["top_skills"]}
    assert skills_map["PostgreSQL"] == 1
    assert skills_map["Kubernetes"] == 1
    assert skills_map["Terraform"] == 1


def test_rate_limit_and_one_failed_batch_preserves_other_batches():
    batch0 = [{"id": "p0", "title": "Dev", "description": "Python and SQL"}]
    batch1 = [{"id": "p1", "title": "Dev", "description": "Java and Docker"}]

    good_out = BatchSkillExtractionOutput(
        items=[PostingSkillExtraction(posting_id="p0", skills=["Python", "SQL", "FastAPI"], experience_signals=[])]
    )

    def side_effect_batch(messages):
        content = messages[1].content
        if "p1" in content:
            raise RuntimeError("429 Too Many Requests")
        return good_out

    mock_structured = MagicMock()
    mock_structured.invoke.side_effect = side_effect_batch
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured

    with patch("agent.nodes._get_llm", return_value=mock_llm):
        res0 = analyze_batch_node({"batch": batch0, "batch_index": 0})
        res1 = analyze_batch_node({"batch": batch1, "batch_index": 1})

    # Batch 0 succeeded with LLM; Batch 1 failed after retries and fell back to regex
    assert res0["batch_results"][0]["llm_succeeded"] is True
    assert res1["batch_results"][0]["used_fallback"] is True
    assert "Java" in res1["batch_results"][0]["posting_skills"]["p1"]
    assert "Docker" in res1["batch_results"][0]["posting_skills"]["p1"]

    state = _base_state(batch0 + batch1)
    state["analysis"] = {"demand": {"total_postings": 2}, "salary": {}}
    # Deliberately out-of-order to test deterministic sorting & merging
    state["batch_results"] = [res1["batch_results"][0], res0["batch_results"][0]]
    merged = merge_analysis_node(state)
    assert merged["analysis"]["skills"]["successful_llm_batches"] == 1
    assert merged["analysis"]["skills"]["failed_llm_batches"] == 1
    assert any("429 Too Many Requests" in e for e in merged["errors"])
    skills_map = {s["skill"]: s["count"] for s in merged["analysis"]["skills"]["top_skills"]}
    assert skills_map["FastAPI"] == 1
    assert skills_map["Java"] == 1


def test_complete_graph_execution_with_268_postings_and_send_api():
    postings_268 = _make_postings(268)

    parsed_mock = MagicMock()
    parsed_mock.invoke.return_value = ParsedRequest(
        role="Software Engineer", location="Austin, Texas", currency="USD", clarification_needed=False
    )
    plan_mock = MagicMock()
    plan_mock.invoke.return_value = SearchPlanOutput(
        title_variations=["Software Engineer"], broadened_location="Texas"
    )
    batch_mock = MagicMock()
    batch_mock.invoke.return_value = BatchSkillExtractionOutput(items=[])
    report_mock = MagicMock()
    report_mock.invoke.return_value = ReportNarrativeOutput(
        hiring_outlook="Competitive",
        hiring_outlook_reason="268 active postings analyzed across 6 batches.",
        summary="Strong demand in Austin.",
        insights=[MarketInsight(title="Python & Java", detail="Widely requested.", confidence="High", evidence_count=134)],
        recommendations=["Lead with Python and Java."],
    )
    bound_mock = MagicMock()
    bound_mock.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{"id": "c268", "name": "fetch_adzuna_jobs", "args": {"job_title": "Software Engineer", "location": "Austin, Texas"}}],
        ),
        AIMessage(content="Fetched 268 postings.", tool_calls=[]),
    ]

    mock_llm = MagicMock()
    def _structured(schema):
        if schema is ParsedRequest:
            return parsed_mock
        if schema is SearchPlanOutput:
            return plan_mock
        if schema is BatchSkillExtractionOutput:
            return batch_mock
        return report_mock

    mock_llm.with_structured_output.side_effect = _structured
    mock_llm.bind_tools.return_value = bound_mock

    adzuna_resp = MagicMock()
    adzuna_resp.raise_for_status.return_value = None
    adzuna_resp.json.return_value = {
        "count": 268,
        "results": [
            {
                "id": p["id"],
                "title": p["title"],
                "company": {"display_name": p["company"]},
                "location": {"display_name": p["location"]},
                "description": p["description"],
                "salary_min": p["salary_min"],
                "salary_max": p["salary_max"],
            }
            for p in postings_268
        ],
    }

    with patch("agent.nodes._get_llm", return_value=mock_llm), \
         patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}), \
         patch("tools.jobs_api.requests.get", return_value=adzuna_resp):
        graph = build_graph()
        res = graph.invoke(_base_state(), config={"configurable": {"thread_id": "p3b-268-full"}})

    report = res["final_report"]
    assert report["demand_total_postings"] == 268
    assert report["run_notes"]["batches_processed"] == 6
    skills_map = {s["skill"]: s["count"] for s in report["top_skills"]}
    assert skills_map["Python"] == 134
    assert skills_map["PostgreSQL"] == 134
    assert skills_map["Java"] == 134
    assert skills_map["Docker"] == 134
