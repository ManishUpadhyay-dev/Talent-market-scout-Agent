"""Phase 5 tests: main.py CLI session, interrupts, and sample file consistency."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from main import _check_credentials, build_cli_initial_state, run_cli_session
from schemas.report import TalentMarketReport


def test_cli_missing_credentials_message():
    with patch.dict("os.environ", {"GOOGLE_API_KEY": "", "ADZUNA_APP_ID": "", "ADZUNA_APP_KEY": ""}, clear=False):
        with patch("main.load_dotenv"):
            msg = _check_credentials()
    assert msg is not None
    assert "GOOGLE_API_KEY" in msg


def test_cli_handles_clarification_and_plan_approval_resumes():
    mock_graph = MagicMock()
    mock_graph.invoke.side_effect = [
        {"__interrupt__": [MagicMock(value={"questions": ["Which city?"]})]},
        {"__interrupt__": [MagicMock(value={"type": "plan_approval", "plan_summary": {"original_job_title": "Engineer", "title_variations": ["Engineer"], "location": "Austin", "country": "us"}, "revisions": 0, "max_revisions": 3})]},
        {
            "final_report": {"role": "Engineer", "location": "Austin", "hiring_outlook": "Competitive"},
            "final_report_markdown": "# Report",
        },
    ]

    answers = iter(["Austin", "approve"])
    res = run_cli_session(
        user_request="Engineer",
        output_format="markdown",
        input_fn=lambda _prompt: next(answers),
        graph=mock_graph,
        save_output=False,
    )
    assert res["final_report"]["location"] == "Austin"
    assert mock_graph.invoke.call_count == 3


def test_sample_outputs_match_pydantic_schema():
    root = Path(__file__).resolve().parent.parent / "samples"
    for sub in ("clear_request", "ambiguous_request"):
        report_json = root / sub / "report.json"
        report_md = root / sub / "report.md"
        qa_md = root / sub / "questions_and_answers.md"
        if report_json.exists():
            data = json.loads(report_json.read_text(encoding="utf-8"))
            validated = TalentMarketReport(**data)
            assert validated.role
            assert report_md.exists() and len(report_md.read_text(encoding="utf-8")) > 50
            assert qa_md.exists() and len(qa_md.read_text(encoding="utf-8")) > 20
