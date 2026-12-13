"""Streamlit web UI for the Talent Market Scout Agent (Framer dark-canvas + 3D assets)."""

import json
import uuid
from typing import Any, Dict, Optional

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from langgraph.types import Command

from agent.graph import build_graph
from agent.memory_store import (
    clear_recruiter_preferences,
    create_store,
    get_recruiter_preferences,
    save_recruiter_preferences,
)
from tools.jobs_api import SUPPORTED_COUNTRIES

load_dotenv()

st.set_page_config(
    page_title="Talent Market Scout Agent",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _inject_framer_3d_theme() -> None:
    """Apply Framer dark-canvas design system with 3D spatial depth and animated 3D hero asset."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700&display=swap');

        :root {
            --canvas: #090909;
            --surface-1: #141414;
            --surface-2: #1c1c1c;
            --hairline: #262626;
            --hairline-soft: #1a1a1a;
            --ink: #ffffff;
            --ink-muted: #999999;
            --accent-blue: #0099ff;
            --grad-violet: linear-gradient(135deg, #6a4cf5 0%, #4b32c3 100%);
            --grad-magenta: linear-gradient(135deg, #d44df0 0%, #8f3bf2 100%);
            --grad-orange: linear-gradient(135deg, #ff7a3d 0%, #ff5577 100%);
        }

        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: var(--canvas) !important;
            color: var(--ink) !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
            font-feature-settings: "cv01" 1, "cv05" 1, "cv09" 1, "cv11" 1, "ss03" 1, "ss07" 1, "dlig" 1;
        }

        .block-container {
            max-width: 1160px !important;
            padding: 1.75rem 1.25rem 3rem 1.25rem !important;
        }

        #MainMenu, footer, [data-testid="InputInstructions"] {
            display: none !important;
        }

        /* Hero Poster Typography */
        .framer-hero-title {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: clamp(34px, 5vw, 68px);
            font-weight: 500;
            line-height: 0.96;
            letter-spacing: -2.8px;
            color: var(--ink);
            margin: 8px 0 16px 0;
        }
        .framer-hero-sub {
            font-size: clamp(15px, 2vw, 18px);
            font-weight: 400;
            line-height: 1.45;
            letter-spacing: -0.18px;
            color: var(--ink-muted);
            max-width: 520px;
            margin-bottom: 20px;
        }
        .framer-section-title {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: clamp(22px, 3vw, 30px);
            font-weight: 500;
            line-height: 1.15;
            letter-spacing: -0.9px;
            color: var(--ink);
            margin: 28px 0 14px 0;
        }

        /* 3D Interactive Hero Stage */
        @keyframes float3d {
            0%, 100% { transform: translateY(0px) rotateX(12deg) rotateY(-14deg); }
            50% { transform: translateY(-10px) rotateX(16deg) rotateY(-8deg); }
        }
        @keyframes orbitGlow {
            0%, 100% { opacity: 0.75; transform: scale(1); }
            50% { opacity: 1; transform: scale(1.06); }
        }
        .hero-3d-stage {
            position: relative;
            height: 270px;
            display: flex;
            align-items: center;
            justify-content: center;
            perspective: 1100px;
        }
        .hero-3d-glow {
            position: absolute;
            width: 220px;
            height: 220px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(106, 76, 245, 0.55) 0%, rgba(212, 77, 240, 0.28) 45%, rgba(9, 9, 9, 0) 75%);
            filter: blur(18px);
            animation: orbitGlow 5s ease-in-out infinite;
        }
        .hero-3d-card {
            position: relative;
            width: 290px;
            padding: 22px;
            border-radius: 26px;
            background: linear-gradient(145deg, rgba(32, 32, 38, 0.92) 0%, rgba(16, 16, 20, 0.96) 100%);
            border: 1px solid rgba(255, 255, 255, 0.16);
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.28),
                0 30px 60px rgba(0, 0, 0, 0.75),
                0 0 40px rgba(106, 76, 245, 0.25);
            transform-style: preserve-3d;
            animation: float3d 6s ease-in-out infinite;
        }
        .hero-3d-orb {
            width: 54px;
            height: 54px;
            border-radius: 50%;
            background: radial-gradient(circle at 30% 30%, #ffffff 0%, #d44df0 35%, #6a4cf5 75%, #2b1a7a 100%);
            box-shadow: 0 10px 25px rgba(212, 77, 240, 0.45), inset -6px -8px 14px rgba(0, 0, 0, 0.4);
            margin-bottom: 16px;
        }
        .hero-3d-chip-row {
            display: flex;
            gap: 8px;
            margin-top: 14px;
            flex-wrap: wrap;
        }
        .hero-3d-chip {
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 100px;
            padding: 5px 10px;
            font-size: 11px;
            font-weight: 500;
            color: #ffffff;
        }

        /* 3D Elevated Form Surface */
        [data-testid="stForm"] {
            background: linear-gradient(180deg, #171717 0%, #111111 100%) !important;
            border: 1px solid var(--hairline) !important;
            border-radius: 24px !important;
            padding: 28px !important;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.14),
                0 28px 56px rgba(0, 0, 0, 0.65) !important;
        }

        label, .stTextInput label, .stSelectbox label, .stTextArea label {
            color: var(--ink-muted) !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            letter-spacing: -0.13px !important;
        }

        .stTextInput > div > div,
        .stTextArea > div > div,
        div[data-baseweb="select"] > div {
            background-color: var(--surface-2) !important;
            color: var(--ink) !important;
            border: 1px solid var(--hairline) !important;
            border-radius: 10px !important;
            box-shadow: inset 0 2px 5px rgba(0, 0, 0, 0.45) !important;
        }

        .stTextInput input, .stTextArea textarea {
            color: var(--ink) !important;
            font-size: 15px !important;
            letter-spacing: -0.15px !important;
        }

        .stTextInput > div > div:focus-within,
        .stTextArea > div > div:focus-within {
            border-color: var(--accent-blue) !important;
            box-shadow: 0 0 0 2px rgba(0, 153, 255, 0.25) !important;
        }

        /* 3D White Pill Primary CTA */
        .stFormSubmitButton > button, .stButton > button {
            background: linear-gradient(180deg, #ffffff 0%, #e8e8e8 100%) !important;
            color: #000000 !important;
            border: none !important;
            border-radius: 100px !important;
            padding: 12px 24px !important;
            font-size: 14px !important;
            font-weight: 600 !important;
            letter-spacing: -0.14px !important;
            min-height: 46px !important;
            margin-top: 8px !important;
            box-shadow:
                inset 0 1px 0 #ffffff,
                0 10px 26px rgba(255, 255, 255, 0.16) !important;
            transition: transform 0.14s ease, box-shadow 0.14s ease !important;
        }
        .stFormSubmitButton > button:hover, .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow:
                inset 0 1px 0 #ffffff,
                0 14px 32px rgba(255, 255, 255, 0.24) !important;
            color: #000000 !important;
        }

        /* 3D Download Pills */
        .stDownloadButton > button {
            background: linear-gradient(180deg, #1f1f1f 0%, #141414 100%) !important;
            color: var(--ink) !important;
            border: 1px solid var(--hairline) !important;
            border-radius: 100px !important;
            padding: 10px 18px !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            min-height: 44px !important;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12), 0 8px 20px rgba(0, 0, 0, 0.45) !important;
        }
        .stDownloadButton > button:hover {
            border-color: var(--accent-blue) !important;
            transform: translateY(-1px);
            color: var(--ink) !important;
        }

        /* 3D Spotlight & Surface Cards */
        .spotlight-card {
            border-radius: 28px;
            padding: 26px;
            color: var(--ink);
            min-height: 152px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.3),
                0 20px 44px rgba(0, 0, 0, 0.55);
            transition: transform 0.18s ease;
        }
        .spotlight-card:hover {
            transform: translateY(-4px);
        }
        .spotlight-violet { background: var(--grad-violet); }
        .spotlight-magenta { background: var(--grad-magenta); }

        .surface-card {
            background: linear-gradient(180deg, #181818 0%, #111111 100%);
            border: 1px solid var(--hairline);
            border-radius: 22px;
            padding: 24px;
            min-height: 152px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.12),
                0 18px 38px rgba(0, 0, 0, 0.5);
            transition: transform 0.18s ease;
        }
        .surface-card:hover {
            transform: translateY(-4px);
        }
        .card-eyebrow {
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.4px;
            color: rgba(255, 255, 255, 0.8);
            text-transform: uppercase;
        }
        .surface-card .card-eyebrow {
            color: var(--ink-muted);
        }
        .card-value {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 30px;
            font-weight: 500;
            line-height: 1.1;
            letter-spacing: -0.9px;
            color: var(--ink);
            margin-top: 12px;
        }
        .card-meta {
            font-size: 13px;
            color: rgba(255, 255, 255, 0.82);
            margin-top: 8px;
        }
        .surface-card .card-meta {
            color: var(--ink-muted);
        }

        /* Equal-height 4-column metric card grid */
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 16px;
            align-items: stretch;
            margin-bottom: 8px;
        }
        .metric-grid .spotlight-card,
        .metric-grid .surface-card {
            height: 100%;
            min-height: 168px;
            justify-content: flex-start;
            box-sizing: border-box;
        }
        .metric-grid .card-value {
            overflow-wrap: anywhere;
        }
        .metric-grid .card-meta {
            margin-top: auto;
            padding-top: 12px;
            line-height: 1.4;
        }
        @media (max-width: 900px) {
            .metric-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 560px) {
            .metric-grid {
                grid-template-columns: 1fr;
            }
        }

        /* 3D Clarification Card */
        .clarify-banner {
            background: linear-gradient(180deg, #1e1e1e 0%, #141414 100%);
            border: 1px solid var(--hairline);
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.14),
                0 0 0 1px rgba(0, 153, 255, 0.28),
                0 20px 40px rgba(0, 0, 0, 0.55);
            border-radius: 22px;
            padding: 24px;
            margin: 24px 0 16px 0;
        }

        /* Pill Tabs (mobile-wrap friendly) */
        .stTabs [data-baseweb="tab-list"] {
            display: flex !important;
            flex-wrap: wrap !important;
            gap: 8px;
            background-color: transparent !important;
            border-bottom: none !important;
            margin-top: 20px;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: var(--canvas) !important;
            color: var(--ink-muted) !important;
            border-radius: 100px !important;
            padding: 8px 16px !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            border: 1px solid var(--hairline-soft) !important;
        }
        .stTabs [aria-selected="true"] {
            background-color: var(--surface-2) !important;
            color: var(--ink) !important;
            border: 1px solid var(--hairline) !important;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12);
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        a { color: var(--accent-blue) !important; }

        /* Mobile & Tablet Responsive Layout */
        @media (max-width: 768px) {
            .block-container {
                padding: 1rem 0.85rem 2.5rem 0.85rem !important;
            }
            .framer-hero-title {
                letter-spacing: -1.4px;
                text-align: center;
                margin: 4px 0 12px 0;
            }
            .framer-hero-sub {
                text-align: center;
                margin: 0 auto 12px auto;
            }
            [data-testid="stForm"] {
                padding: 18px !important;
                border-radius: 18px !important;
            }
            [data-testid="stHorizontalBlock"] {
                gap: 12px !important;
            }
            .spotlight-card, .surface-card {
                min-height: 120px;
                padding: 18px;
                border-radius: 20px;
            }
            .card-value {
                font-size: 24px;
            }
            .clarify-banner {
                padding: 18px;
                border-radius: 18px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    """Initialize persistent Streamlit session state."""
    if "store" not in st.session_state:
        st.session_state.store = create_store()
    if "graph" not in st.session_state:
        st.session_state.graph = build_graph(store=st.session_state.store)
    if "recruiter_id" not in st.session_state:
        st.session_state.recruiter_id = "default_recruiter"
    if "memory_enabled" not in st.session_state:
        st.session_state.memory_enabled = True
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = None
    if "paused_questions" not in st.session_state:
        st.session_state.paused_questions = None
    if "paused_plan" not in st.session_state:
        st.session_state.paused_plan = None
    if "edit_plan_open" not in st.session_state:
        st.session_state.edit_plan_open = False
    if "workflow_status" not in st.session_state:
        st.session_state.workflow_status = None
    if "final_result" not in st.session_state:
        st.session_state.final_result = None
    if "run_error" not in st.session_state:
        st.session_state.run_error = None
    if "has_attempted_submit" not in st.session_state:
        st.session_state.has_attempted_submit = False
    if "scroll_to_approval" not in st.session_state:
        st.session_state.scroll_to_approval = False


def validate_search_inputs(
    role: str,
    country: str,
    location: str,
    experience: str,
    work_type: str,
    currency: str,
) -> Dict[str, str]:
    """Validate mandatory search form fields; optional skills/notes are excluded."""
    errors: Dict[str, str] = {}
    if not (role or "").strip():
        errors["role"] = "Please enter a Job Title / Role."
    if not (country or "").strip():
        errors["country"] = "Please select a Country."
    if not (location or "").strip():
        errors["location"] = "Please enter a Target City / Location."
    if not (experience or "").strip() or experience.startswith("Select"):
        errors["experience"] = "Please select an Experience Level."
    if not (work_type or "").strip() or work_type.startswith("Select"):
        errors["work_type"] = "Please select an Employment Type."
    if not (currency or "").strip():
        errors["currency"] = "Please select a Currency."
    return errors


def _build_initial_state(
    role: str,
    location: str,
    country: str,
    experience: str,
    work_type: str,
    currency: str,
    scout_skills: str,
    notes: str,
) -> Dict[str, Any]:
    """Assemble the initial ScoutState dictionary from form inputs."""
    parts = [
        f"Role: {role.strip()}",
        f"Country: {country.strip()}",
        f"Location: {location.strip()}",
        f"Experience: {experience}",
        f"Work type: {work_type}",
        f"Currency: {currency}",
    ]
    if scout_skills.strip():
        parts.append(f"Skills: {scout_skills.strip()}")
    if notes.strip():
        parts.append(f"Notes: {notes.strip()}")

    user_request = "; ".join(parts)

    return {
        "user_request": user_request,
        "strict_validation": True,
        "recruiter_id": st.session_state.get("recruiter_id", "default_recruiter"),
        "memory_enabled": st.session_state.get("memory_enabled", True),
        "applied_preferences": {},
        "role": role.strip(),
        "location": location.strip(),
        "country": country.strip().lower(),
        "experience": experience,
        "work_type": work_type,
        "currency": currency,
        "clarification_needed": False,
        "clarification_questions": [],
        "clarification_answers": [],
        "clarification_attempts": 0,
        "clarification_stopped_early": False,
        "search_plan": [],
        "require_plan_approval": True,
        "plan_summary": None,
        "plan_approval_status": "pending",
        "plan_revisions": 0,
        "plan_validation_error": None,
        "messages": [],
        "attempt_msg_start": 0,
        "tool_call_count": 0,
        "postings": [],
        "retry_count": 0,
        "batch_results": [],
        "analysis": None,
        "final_report": None,
        "final_report_markdown": None,
        "errors": [],
    }


def _handle_graph_output(output: Dict[str, Any]) -> None:
    """Inspect graph output to check if it paused for clarification/approval or completed."""
    if "__interrupt__" in output and output["__interrupt__"]:
        interrupt_payload = output["__interrupt__"][0].value
        if interrupt_payload.get("type") == "plan_approval":
            st.session_state.paused_questions = None
            st.session_state.paused_plan = interrupt_payload
            st.session_state.workflow_status = "Awaiting approval"
            st.session_state.scroll_to_approval = True
            st.session_state.final_result = None
        else:
            questions = interrupt_payload.get("questions") or [
                "Could you clarify the target role and location?"
            ]
            st.session_state.paused_questions = questions
            st.session_state.paused_plan = None
            st.session_state.workflow_status = "Awaiting clarification"
            st.session_state.scroll_to_approval = False
            st.session_state.final_result = None
    else:
        st.session_state.paused_questions = None
        st.session_state.paused_plan = None
        st.session_state.edit_plan_open = False
        st.session_state.scroll_to_approval = False
        st.session_state.final_result = output
        if output.get("plan_approval_status") == "rejected":
            st.session_state.workflow_status = "Rejected"
        else:
            st.session_state.workflow_status = "Completed"


def _format_money(value: Optional[float], currency: Optional[str]) -> str:
    """Format salary cleanly or display 'Not disclosed'."""
    if value is None:
        return "Not disclosed"
    prefix = f"{currency} " if currency else ""
    return f"{prefix}{value:,.0f}"


def _render_report(state_result: Dict[str, Any]) -> None:
    """Display the final market report in 3D Framer-styled cards and tabs."""
    report = state_result.get("final_report") or {}
    md_text = state_result.get("final_report_markdown") or ""

    if not report:
        st.warning("No report was generated.")
        return

    if state_result.get("clarification_stopped_early") or (report.get("run_notes") or {}).get("clarification_stopped_early"):
        st.warning(
            "Search stopped after 2 clarification attempts because the target role or location "
            "was still unclear. Please enter a specific role and location above to run a market search."
        )

    run_errors = (report.get("run_notes") or {}).get("errors") or []
    if run_errors:
        st.warning("API / Execution Warnings:\n" + "\n".join(f"- {err}" for err in run_errors))

    applied = state_result.get("applied_preferences") or {}
    if applied:
        applied_text = ", ".join(f"{k}: {v}" for k, v in applied.items())
        st.info(f"Applied saved recruiter preferences for missing fields: {applied_text}")

    salary = report.get("salary") or {}
    currency = salary.get("currency")
    outlook = report.get("hiring_outlook", "N/A")
    outlook_reason = report.get("hiring_outlook_reason", "")
    total_postings = report.get("demand_total_postings", 0)
    disclosure_pct = salary.get("salary_disclosure_pct", 0.0)
    median_str = _format_money(salary.get("median_salary"), currency)

    st.markdown(
        f'<div class="framer-section-title">{report.get("role")} · {report.get("location")}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="spotlight-card spotlight-violet">
                <div class="card-eyebrow">Hiring Outlook</div>
                <div class="card-value">{outlook}</div>
                <div class="card-meta">{outlook_reason or "Market competitiveness"}</div>
            </div>
            <div class="surface-card">
                <div class="card-eyebrow">Unique Postings</div>
                <div class="card-value">{total_postings}</div>
                <div class="card-meta">Live deduplicated jobs</div>
            </div>
            <div class="surface-card">
                <div class="card-eyebrow">Salary Disclosure</div>
                <div class="card-value">{disclosure_pct}%</div>
                <div class="card-meta">{salary.get('disclosed_count', 0)} disclosed</div>
            </div>
            <div class="spotlight-card spotlight-magenta">
                <div class="card-eyebrow">Median Salary</div>
                <div class="card-value">{median_str}</div>
                <div class="card-meta">Disclosed postings only</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="framer-section-title">Executive Summary</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="surface-card" style="min-height:auto; margin-bottom:20px;">'
        f'<div style="font-size:16px; line-height:1.55; color:#ffffff;">{report.get("summary", "")}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    dl_col1, dl_col2, _ = st.columns([1, 1, 2])
    json_str = json.dumps(report, indent=2)
    dl_col1.download_button(
        label="Download JSON Report",
        data=json_str,
        file_name="talent_market_report.json",
        mime="application/json",
        use_container_width=True,
    )
    dl_col2.download_button(
        label="Download Markdown Report",
        data=md_text,
        file_name="talent_market_report.md",
        mime="text/markdown",
        use_container_width=True,
    )

    tab_overview, tab_skills, tab_insights, tab_notes = st.tabs(
        ["Demand & Salary", "Top Skills", "Insights & Recommendations", "Markdown Preview"]
    )

    with tab_overview:
        st.markdown("#### Compensation Range (Disclosed Postings Only)")
        st.write(
            f"- **Middle 50% (25th - 75th percentile):** "
            f"{_format_money(salary.get('middle_50_low'), currency)} to "
            f"{_format_money(salary.get('middle_50_high'), currency)}"
        )
        st.write(
            f"- **Min / Max Disclosed:** "
            f"{_format_money(salary.get('min_salary'), currency)} / "
            f"{_format_money(salary.get('max_salary'), currency)}"
        )
        st.write(
            f"- **Disclosed vs. Missing:** {salary.get('disclosed_count', 0)} disclosed / "
            f"{salary.get('missing_salary_count', 0)} missing"
        )

        top_companies = report.get("top_companies") or []
        if top_companies:
            st.markdown("#### Top Hiring Companies")
            st.dataframe(top_companies, use_container_width=True)

    with tab_skills:
        top_skills = report.get("top_skills") or []
        if top_skills:
            st.markdown("#### Most-Requested Skills")
            st.dataframe(top_skills, use_container_width=True)
        else:
            st.info("No skill keywords were extracted from the retrieved postings.")

    with tab_insights:
        st.markdown("#### Key Insights")
        for ins in report.get("insights") or []:
            st.markdown(
                f"- **{ins.get('title')}** "
                f"*(Confidence: {ins.get('confidence')} | Evidence: {ins.get('evidence_count')} postings)*: "
                f"{ins.get('detail')}"
            )

        st.markdown("#### Recommendations")
        sr = report.get("structured_recommendations")
        if isinstance(sr, dict):
            st.markdown(f"- **Suggested Job Title:** {sr.get('suggested_job_title')}")
            st.markdown(f"- **Recommended Salary Band:** {sr.get('recommended_salary_band')}")
            st.markdown(f"- **Lead Skills:** {', '.join(sr.get('lead_skills') or []) or 'None'}")
            st.markdown(f"- **Confidence:** {sr.get('confidence')} *(Evidence: {sr.get('evidence_counts')})*")
        for rec in report.get("recommendations") or []:
            st.markdown(f"- {rec}")

    with tab_notes:
        st.markdown(md_text)


def _render_3d_globe() -> None:
    """Render an interactive 3D Earth globe with avatar markers and #4da6ff atmosphere."""
    globe_html = """
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        html, body {
          margin: 0;
          padding: 0;
          width: 100%;
          height: 100%;
          background: #090909;
          overflow: hidden;
          display: flex;
          align-items: center;
          justify-content: center;
          font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        #globeViz {
          width: 100%;
          height: 330px;
          cursor: grab;
        }
        #globeViz:active {
          cursor: grabbing;
        }
        .marker-wrap {
          display: flex;
          flex-direction: column;
          align-items: center;
          pointer-events: auto;
          cursor: pointer;
          transform: translate(-50%, -50%);
        }
        .marker-avatar {
          width: 28px;
          height: 28px;
          border-radius: 50%;
          object-fit: cover;
          border: 2px solid #4da6ff;
          box-shadow: 0 4px 12px rgba(77, 166, 255, 0.45);
          background: #141414;
          transition: transform 0.15s ease;
        }
        .marker-wrap:hover .marker-avatar {
          transform: scale(1.22);
        }
        .marker-label {
          margin-top: 3px;
          padding: 2px 7px;
          border-radius: 999px;
          background: rgba(9, 9, 9, 0.85);
          border: 1px solid rgba(255, 255, 255, 0.18);
          color: #ffffff;
          font-size: 10px;
          font-weight: 500;
          white-space: nowrap;
          opacity: 0;
          transition: opacity 0.15s ease;
        }
        .marker-wrap:hover .marker-label {
          opacity: 1;
        }
      </style>
      <script src="https://unpkg.com/three"></script>
      <script src="https://unpkg.com/globe.gl"></script>
    </head>
    <body>
      <div id="globeViz"></div>
      <script>
        const sampleMarkers = [
          { lat: 40.7128, lng: -74.006, src: "https://assets.aceternity.com/avatars/1.webp", label: "New York" },
          { lat: 51.5074, lng: -0.1278, src: "https://assets.aceternity.com/avatars/2.webp", label: "London" },
          { lat: 35.6762, lng: 139.6503, src: "https://assets.aceternity.com/avatars/3.webp", label: "Tokyo" },
          { lat: -33.8688, lng: 151.2093, src: "https://assets.aceternity.com/avatars/4.webp", label: "Sydney" },
          { lat: 48.8566, lng: 2.3522, src: "https://assets.aceternity.com/avatars/5.webp", label: "Paris" },
          { lat: 28.6139, lng: 77.209, src: "https://assets.aceternity.com/avatars/6.webp", label: "New Delhi" },
          { lat: 55.7558, lng: 37.6173, src: "https://assets.aceternity.com/avatars/7.webp", label: "Moscow" },
          { lat: -22.9068, lng: -43.1729, src: "https://assets.aceternity.com/avatars/8.webp", label: "Rio de Janeiro" },
          { lat: 31.2304, lng: 121.4737, src: "https://assets.aceternity.com/avatars/9.webp", label: "Shanghai" },
          { lat: 25.2048, lng: 55.2708, src: "https://assets.aceternity.com/avatars/10.webp", label: "Dubai" },
          { lat: -34.6037, lng: -58.3816, src: "https://assets.aceternity.com/avatars/11.webp", label: "Buenos Aires" },
          { lat: 1.3521, lng: 103.8198, src: "https://assets.aceternity.com/avatars/12.webp", label: "Singapore" },
          { lat: 37.5665, lng: 126.978, src: "https://assets.aceternity.com/avatars/13.webp", label: "Seoul" }
        ];

        const container = document.getElementById("globeViz");
        const initialW = container.clientWidth || 340;
        const initialH = initialW < 360 ? 260 : 320;
        container.style.height = initialH + "px";

        const world = Globe()(container)
          .width(initialW)
          .height(initialH)
          .backgroundColor("#090909")
          .globeImageUrl("https://unpkg.com/three-globe/example/img/earth-blue-marble.jpg")
          .bumpImageUrl("https://unpkg.com/three-globe/example/img/earth-topology.png")
          .showAtmosphere(true)
          .atmosphereColor("#4da6ff")
          .atmosphereAltitude(0.18)
          .htmlElementsData(sampleMarkers)
          .htmlElement(d => {
            const el = document.createElement("div");
            el.className = "marker-wrap";
            el.innerHTML = `<img class="marker-avatar" src="${d.src}" alt="${d.label}" /><span class="marker-label">${d.label}</span>`;
            el.onclick = () => {
              world.pointOfView({ lat: d.lat, lng: d.lng, altitude: 1.85 }, 800);
            };
            return el;
          });

        const globeMat = world.globeMaterial();
        globeMat.bumpScale = 5;

        world.pointOfView({ lat: 28.6139, lng: 77.209, altitude: 2.05 });
        world.controls().autoRotate = true;
        world.controls().autoRotateSpeed = 0.3;
        world.controls().enableZoom = false;

        window.addEventListener("resize", () => {
          const w = container.clientWidth || 320;
          const h = w < 360 ? 260 : 320;
          container.style.height = h + "px";
          world.width(w).height(h);
        });
      </script>
    </body>
    </html>
    """
    components.html(globe_html, height=335)


def main() -> None:
    """Render the Talent Market Scout Agent web interface."""
    _inject_framer_3d_theme()
    _init_session_state()

    hero_left, hero_right = st.columns([1.3, 1], vertical_alignment="center")
    with hero_left:
        st.markdown(
            """
            <h1 class="framer-hero-title">Scout Talent Markets<br/>With Precision</h1>
            <p class="framer-hero-sub">
                Analyze Live Job Demand, Compensation Benchmarks, and in-demand Skills for any Role and Location
            </p>
            """,
            unsafe_allow_html=True,
        )
    with hero_right:
        _render_3d_globe()

    country_options = list(SUPPORTED_COUNTRIES.keys())
    if "form_errors" not in st.session_state:
        st.session_state.form_errors = {}

    if st.session_state.has_attempted_submit and "form_role" in st.session_state:
        st.session_state.form_errors = validate_search_inputs(
            st.session_state.get("form_role", ""),
            st.session_state.get("form_country", ""),
            st.session_state.get("form_location", ""),
            st.session_state.get("form_experience", ""),
            st.session_state.get("form_work_type", ""),
            st.session_state.get("form_currency", ""),
        )

    with st.form("hiring_request_form"):
        col_a, col_b = st.columns(2)
        with col_a:
            role = st.text_input(
                "Job Title / Role *",
                placeholder="e.g., Software Engineer",
                key="form_role",
            )
            if "role" in st.session_state.form_errors:
                st.error(st.session_state.form_errors["role"])

            country = st.selectbox(
                "Country *",
                options=country_options,
                index=0,
                format_func=lambda code: f"{SUPPORTED_COUNTRIES[code]} ({code})",
                key="form_country",
            )
            if "country" in st.session_state.form_errors:
                st.error(st.session_state.form_errors["country"])

            experience = st.selectbox(
                "Experience Level *",
                ["Select experience level...", "Entry / Junior", "Mid-level", "Senior", "Staff / Lead"],
                index=0,
                key="form_experience",
            )
            if "experience" in st.session_state.form_errors:
                st.error(st.session_state.form_errors["experience"])

            scout_skills = st.text_input(
                "Scout Skills (Optional)",
                placeholder="e.g., Python, PostgreSQL, Docker",
                key="form_scout_skills",
            )
        with col_b:
            location = st.text_input(
                "Target City / Location *",
                placeholder="e.g., Noida, Bangalore, or London",
                key="form_location",
            )
            if "location" in st.session_state.form_errors:
                st.error(st.session_state.form_errors["location"])

            work_type = st.selectbox(
                "Employment Type *",
                ["Select employment type...", "Full-time", "Contract", "Remote", "Hybrid", "Onsite"],
                index=0,
                key="form_work_type",
            )
            if "work_type" in st.session_state.form_errors:
                st.error(st.session_state.form_errors["work_type"])

            currency = st.selectbox(
                "Currency *",
                ["INR", "USD", "GBP", "EUR", "CAD", "AUD"],
                index=0,
                key="form_currency",
            )
            if "currency" in st.session_state.form_errors:
                st.error(st.session_state.form_errors["currency"])

            notes = st.text_input(
                "Additional Context (Optional)",
                placeholder="e.g., Immediate joiner or product team",
                key="form_notes",
            )

        submitted = st.form_submit_button("Run Talent Market Scout", use_container_width=True)

    with st.expander("Recruiter Preferences (Long-Term Session Memory)", expanded=False):
        st.caption(
            "Saved in InMemoryStore for this running session (resets on server restart). "
            "Explicit form inputs always override saved preferences."
        )
        pref_col1, pref_col2 = st.columns([2, 1])
        with pref_col1:
            recruiter_id_input = st.text_input(
                "Recruiter Profile ID",
                value=st.session_state.recruiter_id,
                key="recruiter_id_input",
            )
            st.session_state.recruiter_id = recruiter_id_input.strip() or "default_recruiter"
        with pref_col2:
            st.session_state.memory_enabled = st.checkbox(
                "Enable Preference Memory",
                value=st.session_state.memory_enabled,
            )

        current_prefs = get_recruiter_preferences(
            st.session_state.store, st.session_state.recruiter_id
        )
        st.write(
            f"**Saved for `{st.session_state.recruiter_id}`:** "
            f"Location: `{current_prefs.get('default_location') or 'None'}` · "
            f"Currency: `{current_prefs.get('preferred_currency') or 'None'}` · "
            f"Work Type: `{current_prefs.get('preferred_work_type') or 'None'}` · "
            f"Experience: `{current_prefs.get('preferred_experience') or 'None'}`"
        )

        p_a, p_b, p_c, p_d = st.columns(4)
        pref_loc = p_a.text_input(
            "Default Location",
            value=current_prefs.get("default_location") or "",
            placeholder="e.g., Bangalore",
        )
        pref_cur = p_b.selectbox(
            "Preferred Currency",
            ["None", "USD", "INR", "GBP", "EUR", "CAD", "AUD"],
            index=(
                ["None", "USD", "INR", "GBP", "EUR", "CAD", "AUD"].index(current_prefs["preferred_currency"])
                if current_prefs.get("preferred_currency") in ["USD", "INR", "GBP", "EUR", "CAD", "AUD"]
                else 0
            ),
        )
        pref_wt = p_c.selectbox(
            "Preferred Work Type",
            ["None", "Full-time", "Contract", "Remote", "Hybrid", "Onsite"],
            index=(
                ["None", "Full-time", "Contract", "Remote", "Hybrid", "Onsite"].index(current_prefs["preferred_work_type"])
                if current_prefs.get("preferred_work_type") in ["Full-time", "Contract", "Remote", "Hybrid", "Onsite"]
                else 0
            ),
        )
        pref_exp = p_d.selectbox(
            "Preferred Experience",
            ["None", "Entry / Junior", "Mid-level", "Senior", "Staff / Lead"],
            index=(
                ["None", "Entry / Junior", "Mid-level", "Senior", "Staff / Lead"].index(current_prefs["preferred_experience"])
                if current_prefs.get("preferred_experience") in ["Entry / Junior", "Mid-level", "Senior", "Staff / Lead"]
                else 0
            ),
        )

        btn_save, btn_clear = st.columns(2)
        if btn_save.button("Update Preferences", use_container_width=True):
            save_recruiter_preferences(
                st.session_state.store,
                st.session_state.recruiter_id,
                {
                    "default_location": pref_loc.strip() or None,
                    "preferred_currency": None if pref_cur == "None" else pref_cur,
                    "preferred_work_type": None if pref_wt == "None" else pref_wt,
                    "preferred_experience": None if pref_exp == "None" else pref_exp,
                },
            )
            st.rerun()
        if btn_clear.button("Clear Preferences", use_container_width=True):
            clear_recruiter_preferences(st.session_state.store, st.session_state.recruiter_id)
            st.rerun()

    if submitted:
        st.session_state.run_error = None
        validation_errors = validate_search_inputs(
            role, country, location, experience, work_type, currency
        )
        st.session_state.form_errors = validation_errors
        if validation_errors:
            st.session_state.has_attempted_submit = True
            st.rerun()
        else:
            st.session_state.has_attempted_submit = False
            st.session_state.thread_id = str(uuid.uuid4())
            initial_state = _build_initial_state(
                role, location, country, experience, work_type, currency, scout_skills, notes
            )
            config = {"configurable": {"thread_id": st.session_state.thread_id}}

            with st.spinner("Scouting live job market data..."):
                try:
                    output = st.session_state.graph.invoke(initial_state, config=config)
                    _handle_graph_output(output)
                except Exception as exc:
                    st.session_state.run_error = str(exc)

    if st.session_state.workflow_status:
        st.caption(f"Workflow Status: **{st.session_state.workflow_status}**")

    if st.session_state.run_error:
        st.error(f"An error occurred: {st.session_state.run_error}")

    if st.session_state.paused_plan:
        plan_info = st.session_state.paused_plan
        summary = plan_info.get("plan_summary") or {}
        st.markdown(
            f"""
            <div id="plan-approval-anchor"></div>
            <div class="clarify-banner">
                <div class="card-eyebrow" style="color:#0099ff; margin-bottom:8px;">
                    PLAN EDITS USED: {plan_info.get('revisions', 0)} OF {plan_info.get('max_revisions', 3)}
                </div>
                <p style='margin:4px 0; color:#ffffff;'><strong>Title:</strong> {summary.get('original_job_title')}</p>
                <p style='margin:4px 0; color:#ffffff;'><strong>Variations:</strong> {', '.join(summary.get('title_variations') or [])}</p>
                <p style='margin:4px 0; color:#ffffff;'><strong>Location / Country:</strong> {summary.get('location')} ({summary.get('country')})</p>
                <p style='margin:4px 0; color:#ffffff;'><strong>Experience / Work Type / Currency:</strong> {summary.get('experience')} · {summary.get('work_type')} · {summary.get('currency')}</p>
                <p style='margin:4px 0; color:#cccccc;'><strong>Filters:</strong> {summary.get('search_filters')} | Pages: {summary.get('max_pages')} × {summary.get('results_per_page')}</p>
                <p style='margin:4px 0; color:#999999;'>{summary.get('rationale', '')}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if plan_info.get("validation_error"):
            st.error(plan_info["validation_error"])

        b_app, b_edit, b_rej = st.columns(3)
        config = {"configurable": {"thread_id": st.session_state.thread_id}}

        if b_app.button("Approve Plan", use_container_width=True):
            st.session_state.workflow_status = "Search in progress"
            with st.spinner("Approved! Fetching live jobs and analyzing market..."):
                output = st.session_state.graph.invoke(Command(resume={"action": "approve"}), config=config)
                _handle_graph_output(output)
                st.rerun()

        if b_edit.button("Edit Plan", use_container_width=True):
            st.session_state.edit_plan_open = not st.session_state.edit_plan_open

        if b_rej.button("Reject Plan", use_container_width=True):
            output = st.session_state.graph.invoke(Command(resume={"action": "reject"}), config=config)
            _handle_graph_output(output)
            st.rerun()

        if st.session_state.edit_plan_open:
            with st.form("edit_plan_form"):
                e_titles = st.text_input(
                    "Job Title Variations (comma-separated)",
                    value=", ".join(summary.get("title_variations") or []),
                )
                e_loc = st.text_input("Location", value=summary.get("location") or "")
                e_exp = st.text_input("Experience Level", value=summary.get("experience") or "")
                e_wt = st.text_input("Work Type", value=summary.get("work_type") or "")
                e_cur = st.text_input("Currency", value=summary.get("currency") or "")
                e_days = st.number_input(
                    "Date Range (Days)",
                    min_value=1,
                    max_value=365,
                    value=int((summary.get("search_filters") or {}).get("date_range_days", 30)),
                )
                save_edits = st.form_submit_button("Save Plan Edits", use_container_width=True)
            if save_edits:
                output = st.session_state.graph.invoke(
                    Command(
                        resume={
                            "action": "edit",
                            "edits": {
                                "title_variations": e_titles,
                                "location": e_loc,
                                "experience": e_exp,
                                "work_type": e_wt,
                                "currency": e_cur,
                                "date_range_days": int(e_days),
                            },
                        }
                    ),
                    config=config,
                )
                st.session_state.edit_plan_open = False
                _handle_graph_output(output)
                st.rerun()

        if st.session_state.scroll_to_approval:
            components.html(
                """
                <script>
                try {
                    const el = window.parent.document.getElementById("plan-approval-anchor");
                    if (el) { el.scrollIntoView({ behavior: "smooth", block: "start" }); }
                } catch (e) {}
                </script>
                """,
                height=0,
            )
            st.session_state.scroll_to_approval = False

    if st.session_state.paused_questions:
        questions_html = "".join(
            f"<p style='margin:6px 0; color:#ffffff;'><strong>{idx}.</strong> {q}</p>"
            for idx, q in enumerate(st.session_state.paused_questions, start=1)
        )
        st.markdown(
            f"""
            <div class="clarify-banner">
                <div class="card-eyebrow" style="color:#0099ff; margin-bottom:8px;">Quick Clarification</div>
                {questions_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("clarification_form"):
            answer = st.text_area(
                "Your Answer",
                placeholder="e.g., Senior Software Engineer in Austin, Texas",
            )
            resumed = st.form_submit_button("Continue Search", use_container_width=True)

        if resumed:
            if not answer.strip():
                st.error("Please enter an answer to continue.")
            else:
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                with st.spinner("Resuming search and analyzing job postings..."):
                    try:
                        output = st.session_state.graph.invoke(
                            Command(resume=answer.strip()),
                            config=config,
                        )
                        _handle_graph_output(output)
                        st.rerun()
                    except Exception as exc:
                        st.session_state.run_error = str(exc)

    if st.session_state.final_result:
        _render_report(st.session_state.final_result)


if __name__ == "__main__":
    main()
