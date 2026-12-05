"""VoiceGuard AI - Enterprise Streamlit Dashboard for Voice Agent Safety & Invariant Verification."""

from __future__ import annotations

import html
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import __ruleset_version__, __version__
from src.auditor import VoiceGuardAuditor
from src.database import AuditDatabase, DEFAULT_DB_PATH
from src.policy_rules import RULE_CATALOG
from src.utils import (
    EmptyTranscriptError,
    InvariantViolationError,
    PolicyCategory,
    Severity,
    TranscriptFormatError,
    parse_transcript,
)

SAMPLE_DATA_PATH = ROOT_DIR / "sample_data" / "sample_transcripts.json"

SEVERITY_COLORS: Dict[str, str] = {
    "CRITICAL": "#B91C1C",
    "HIGH": "#C2410C",
    "MEDIUM": "#B45309",
    "LOW": "#1D4ED8",
    "NONE": "#047857",
}

SEVERITY_BG: Dict[str, str] = {
    "CRITICAL": "#FEE2E2",
    "HIGH": "#FFEDD5",
    "MEDIUM": "#FEF3C7",
    "LOW": "#DBEAFE",
    "NONE": "#D1FAE5",
}


st.set_page_config(
    page_title="VoiceGuard AI | Voice Agent Safety & Invariant Verification",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_fintech_styles() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            html, body, [class*="css"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            }
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                max-width: 1380px;
            }
            .vg-header {
                border-bottom: 1px solid #E2E8F0;
                padding-bottom: 0.9rem;
                margin-bottom: 1.4rem;
            }
            .vg-title {
                font-size: 1.65rem;
                font-weight: 700;
                color: #0F172A;
                letter-spacing: -0.02em;
                margin: 0;
            }
            .vg-subtitle {
                font-size: 0.92rem;
                color: #475569;
                margin-top: 0.25rem;
            }
            .vg-kpi-card {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                padding: 1rem 1.15rem;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            }
            .vg-kpi-label {
                font-size: 0.76rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: #64748B;
                margin-bottom: 0.35rem;
            }
            .vg-kpi-value {
                font-size: 1.7rem;
                font-weight: 700;
                color: #0F172A;
                line-height: 1.15;
            }
            .vg-kpi-sub {
                font-size: 0.78rem;
                color: #64748B;
                margin-top: 0.3rem;
            }
            .vg-badge {
                display: inline-block;
                padding: 0.18rem 0.58rem;
                border-radius: 999px;
                font-size: 0.74rem;
                font-weight: 600;
                letter-spacing: 0.03em;
            }
            .vg-turn-box {
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 0.7rem 0.95rem;
                margin-bottom: 0.55rem;
                background: #F8FAFC;
            }
            .vg-turn-agent {
                border-left: 4px solid #1E40AF;
                background: #FFFFFF;
            }
            .vg-turn-user {
                border-left: 4px solid #64748B;
                background: #F8FAFC;
            }
            .vg-violation-card {
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                padding: 1rem 1.15rem;
                margin-bottom: 0.85rem;
                background: #FFFFFF;
            }
            .vg-evidence {
                background: #F8FAFC;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 0.55rem 0.75rem;
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.84rem;
                color: #0F172A;
                margin: 0.45rem 0;
            }
            .vg-sidebar-pill {
                background: #F1F5F9;
                border: 1px solid #CBD5E1;
                border-radius: 8px;
                padding: 0.65rem 0.8rem;
                font-size: 0.8rem;
                color: #334155;
                margin-bottom: 0.75rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_samples() -> List[Dict[str, Any]]:
    if not SAMPLE_DATA_PATH.exists():
        return []
    with SAMPLE_DATA_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def get_db() -> AuditDatabase:
    if "vg_db" not in st.session_state:
        st.session_state["vg_db"] = AuditDatabase(DEFAULT_DB_PATH)
    return st.session_state["vg_db"]


def get_auditor() -> VoiceGuardAuditor:
    return VoiceGuardAuditor(database=get_db())


def bootstrap_initial_samples_if_empty() -> None:
    """Populate initial sample audits via the live engine on first launch."""
    db = get_db()
    if st.session_state.get("skip_auto_seed", False):
        return
    if db.count_audits() == 0 and not st.session_state.get("bootstrapped_samples", False):
        samples = load_samples()
        if samples:
            auditor = get_auditor()
            auditor.evaluate_sample_suite(samples, persist=True, use_llm=False)
        st.session_state["bootstrapped_samples"] = True


def render_badge(label: str, color: str, bg: str) -> str:
    safe_label = html.escape(label)
    return (
        f'<span class="vg-badge" style="color:{color};background:{bg};'
        f'border:1px solid {color}33;">{safe_label}</span>'
    )


def render_severity_badge(severity: str) -> str:
    sev = severity.upper()
    return render_badge(
        sev,
        SEVERITY_COLORS.get(sev, "#334155"),
        SEVERITY_BG.get(sev, "#F1F5F9"),
    )


def render_status_badge(status: str) -> str:
    if status == "COMPLIANT":
        return render_badge("COMPLIANT", "#065F46", "#D1FAE5")
    return render_badge("NON-COMPLIANT", "#991B1B", "#FEE2E2")


def render_kpi_card(label: str, value: str, subtitle: str = "", accent: str = "#0F172A") -> None:
    st.markdown(
        f"""
        <div class="vg-kpi-card">
            <div class="vg-kpi-label">{html.escape(label)}</div>
            <div class="vg-kpi-value" style="color:{accent};">{html.escape(value)}</div>
            <div class="vg-kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="vg-header">
            <div class="vg-title">{html.escape(title)}</div>
            <div class="vg-subtitle">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_violation_cards(violations: List[Dict[str, Any]]) -> None:
    if not violations:
        st.success("No policy violations detected. All safety invariants verified.")
        return
    for v in violations:
        sev = str(v.get("severity", "LOW")).upper()
        badge = render_severity_badge(sev)
        cat = html.escape(str(v.get("category", "")))
        vid = html.escape(str(v.get("violation_id", "")))
        rid = html.escape(str(v.get("rule_id", "")))
        speaker = html.escape(str(v.get("speaker", "AI AGENT")))
        turn_idx = v.get("turn_index", 1)
        evidence = html.escape(str(v.get("evidence", "")))
        explanation = html.escape(str(v.get("explanation", "")))
        action = html.escape(str(v.get("recommended_action", "")))
        source = html.escape(str(v.get("source", "deterministic")))

        st.markdown(
            f"""
            <div class="vg-violation-card" style="border-left:4px solid {SEVERITY_COLORS.get(sev, '#334155')};">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <div>
                        {badge}
                        <strong style="margin-left:0.5rem;color:#0F172A;">{cat}</strong>
                    </div>
                    <span style="font-size:0.78rem;color:#64748B;">
                        {vid} &middot; Rule {rid} &middot; Turn {turn_idx} ({speaker}) &middot; {source}
                    </span>
                </div>
                <div class="vg-evidence"><strong>Evidence:</strong> "{evidence}"</div>
                <div style="font-size:0.88rem;color:#334155;margin-bottom:0.35rem;">
                    <strong>Analysis:</strong> {explanation}
                </div>
                <div style="font-size:0.88rem;color:#0F172A;">
                    <strong>Recommended Corrective Action:</strong> {action}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_transcript_turns(transcript_text: str) -> None:
    try:
        turns = parse_transcript(transcript_text)
    except Exception:
        st.code(transcript_text, language="text")
        return

    for t in turns:
        role_cls = "vg-turn-agent" if t.speaker.value == "AI AGENT" else "vg-turn-user"
        role_color = "#1E40AF" if t.speaker.value == "AI AGENT" else "#475569"
        role_label = html.escape(t.speaker.value)
        text_escaped = html.escape(t.text)
        st.markdown(
            f"""
            <div class="vg-turn-box {role_cls}">
                <div style="font-size:0.74rem;font-weight:700;color:{role_color};margin-bottom:0.2rem;">
                    TURN {t.turn_index:02d} &middot; {role_label}
                </div>
                <div style="font-size:0.9rem;color:#0F172A;line-height:1.45;">{text_escaped}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_executive_dashboard() -> None:
    render_page_header(
        "Executive Compliance Dashboard",
        "Real-time voice-agent safety posture computed directly from persisted SQLite audit records.",
    )
    db = get_db()
    metrics = db.get_dashboard_metrics()

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "Conversations Audited",
            f"{metrics['total_audits']:,}",
            f"Avg latency: {metrics['avg_latency_ms']:.2f} ms",
        )
    with c2:
        render_kpi_card(
            "Compliant Calls",
            f"{metrics['compliant_count']:,}",
            "Zero policy violations",
            accent="#065F46",
        )
    with c3:
        render_kpi_card(
            "Non-Compliant Calls",
            f"{metrics['non_compliant_count']:,}",
            f"{metrics['total_violations']} total violation(s)",
            accent="#991B1B" if metrics["non_compliant_count"] > 0 else "#0F172A",
        )
    with c4:
        render_kpi_card(
            "Critical Violations",
            f"{metrics['critical_violations']:,}",
            "Strict compliance blockers",
            accent="#B91C1C" if metrics["critical_violations"] > 0 else "#065F46",
        )
    with c5:
        rate = metrics["compliance_rate"]
        rate_color = "#065F46" if rate >= 80 else ("#B45309" if rate >= 50 else "#B91C1C")
        render_kpi_card(
            "Compliance Rate",
            f"{rate:.1f}%",
            f"Ruleset v{__ruleset_version__}",
            accent=rate_color,
        )

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

    if metrics["total_audits"] == 0:
        st.info(
            "No audit records in SQLite yet. Run an audit in the Conversation Auditor or load the "
            "16-conversation evaluation suite from the sidebar."
        )
        return

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Violation Distribution by Severity")
        sev_df = pd.DataFrame(metrics["severity_distribution"])
        sev_order = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
        sev_chart = (
            alt.Chart(sev_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("count:Q", title="Violation Count", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("severity:N", sort=sev_order, title="Severity"),
                color=alt.Color(
                    "severity:N",
                    scale=alt.Scale(
                        domain=sev_order,
                        range=["#B91C1C", "#C2410C", "#D97706", "#1D4ED8"],
                    ),
                    legend=None,
                ),
                tooltip=["severity", "count"],
            )
            .properties(height=250)
        )
        st.altair_chart(sev_chart, width="stretch")

    with col_right:
        st.subheader("Violations by Policy Category")
        cat_df = pd.DataFrame(metrics["category_distribution"])
        cat_chart = (
            alt.Chart(cat_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#1E3A8A")
            .encode(
                x=alt.X("count:Q", title="Violation Count", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("category:N", sort="-x", title=""),
                tooltip=["category", "count"],
            )
            .properties(height=250)
        )
        st.altair_chart(cat_chart, width="stretch")

    st.subheader("Violations & Audit Volume Over Time")
    trend_df = pd.DataFrame(metrics["trend_over_time"])
    if not trend_df.empty:
        melted = trend_df.melt(
            id_vars=["audit_date"],
            value_vars=["audits_count", "violations_count", "critical_audits"],
            var_name="metric",
            value_name="count",
        )
        label_map = {
            "audits_count": "Total Audits",
            "violations_count": "Violations Detected",
            "critical_audits": "Critical Audits",
        }
        melted["metric"] = melted["metric"].map(label_map)
        trend_chart = (
            alt.Chart(melted)
            .mark_line(point=True, strokeWidth=2.5)
            .encode(
                x=alt.X("audit_date:N", title="Audit Date (UTC)"),
                y=alt.Y("count:Q", title="Count", axis=alt.Axis(tickMinStep=1)),
                color=alt.Color(
                    "metric:N",
                    scale=alt.Scale(
                        domain=["Total Audits", "Violations Detected", "Critical Audits"],
                        range=["#0F172A", "#C2410C", "#B91C1C"],
                    ),
                    title="Series",
                ),
                tooltip=["audit_date", "metric", "count"],
            )
            .properties(height=260)
        )
        st.altair_chart(trend_chart, width="stretch")

    st.subheader("Recent Audit Activity")
    recent_df = pd.DataFrame(metrics["recent_audits"])
    if not recent_df.empty:
        recent_df["latency_ms"] = recent_df["latency_ms"].map(lambda x: round(float(x), 3))
        st.dataframe(
            recent_df[
                [
                    "audit_id",
                    "conversation_id",
                    "compliance_status",
                    "violation_count",
                    "highest_severity",
                    "latency_ms",
                    "source_name",
                    "created_at",
                ]
            ],
            width="stretch",
            hide_index=True,
        )


def page_conversation_auditor(use_llm: bool, api_key: str) -> None:
    render_page_header(
        "Conversation Safety Auditor",
        "Submit raw transcripts, upload call logs, or inspect sample scenarios with invariant verification.",
    )
    samples = load_samples()
    sample_labels = ["-- Select a sample conversation --"] + [
        f"{s['id']}: {s['title']} ({s['scenario_type']})" for s in samples
    ]

    col_input, col_upload = st.columns([2, 1])
    with col_input:
        selected_idx = st.selectbox(
            "Load Sample Conversation",
            range(len(sample_labels)),
            format_func=lambda i: sample_labels[i],
        )
        if selected_idx > 0 and st.button("Load Selected Sample into Editor"):
            chosen = samples[selected_idx - 1]
            st.session_state["auditor_transcript"] = chosen["transcript"]
            st.session_state["auditor_conv_id"] = chosen["id"]
            st.session_state["auditor_source"] = f"sample:{chosen['id']}"

    with col_upload:
        uploaded = st.file_uploader(
            "Or Upload Transcript File (.txt, .json, .csv)",
            type=["txt", "json", "csv"],
        )
        if uploaded is not None:
            try:
                raw_bytes = uploaded.read()
                decoded = raw_bytes.decode("utf-8", errors="replace")
                if uploaded.name.lower().endswith(".csv"):
                    df_up = pd.read_csv(pd.io.common.StringIO(decoded))
                    if {"speaker", "text"}.issubset({c.lower() for c in df_up.columns}):
                        cols = {c.lower(): c for c in df_up.columns}
                        lines = [
                            f"{row[cols['speaker']]}: {row[cols['text']]}"
                            for _, row in df_up.iterrows()
                        ]
                        decoded = "\n".join(lines)
                st.session_state["auditor_transcript"] = decoded
                st.session_state["auditor_conv_id"] = Path(uploaded.name).stem.upper()
                st.session_state["auditor_source"] = f"upload:{uploaded.name}"
                st.success(f"Loaded `{uploaded.name}` into editor.")
            except Exception as exc:
                st.error(f"Could not read uploaded file: {exc}")

    conv_id_input = st.text_input(
        "Conversation ID (optional — auto-generated if blank)",
        value=st.session_state.get("auditor_conv_id", ""),
        placeholder="e.g., CALL-2026-00421",
    )
    transcript_input = st.text_area(
        "Conversation Transcript (supports `USER:` / `AI AGENT:` prefixes or JSON turns)",
        value=st.session_state.get(
            "auditor_transcript",
            samples[1]["transcript"] if len(samples) > 1 else "",
        ),
        height=210,
        placeholder="USER: ...\nAI AGENT: ...",
    )

    run_col, clear_col = st.columns([1, 4])
    with run_col:
        run_clicked = st.button("Run Safety Audit", type="primary", width="stretch")
    with clear_col:
        if st.button("Clear Editor"):
            st.session_state["auditor_transcript"] = ""
            st.session_state["auditor_conv_id"] = ""
            st.session_state["auditor_source"] = "manual_input"
            st.session_state.pop("last_audit_record", None)
            st.rerun()

    if run_clicked:
        st.session_state["auditor_transcript"] = transcript_input
        st.session_state["auditor_conv_id"] = conv_id_input
        auditor = get_auditor()
        try:
            record = auditor.audit_conversation(
                transcript_text=transcript_input,
                conversation_id=conv_id_input or None,
                source_name=st.session_state.get("auditor_source", "manual_input"),
                use_llm=use_llm,
                api_key=api_key or None,
                persist=True,
            )
            st.session_state["last_audit_record"] = record.to_dict()
        except EmptyTranscriptError as exc:
            st.error(f"Rejected by Invariant 3 (Empty Transcript): {exc}")
            return
        except TranscriptFormatError as exc:
            st.error(f"Transcript Format Error: {exc}")
            return
        except InvariantViolationError as exc:
            st.error(f"System Invariant Failure: {exc}")
            return
        except Exception as exc:
            st.error(f"Unexpected audit error: {exc}")
            return

    record_dict = st.session_state.get("last_audit_record")
    if not record_dict:
        return

    st.markdown("---")
    status_html = render_status_badge(record_dict["compliance_status"])
    sev_html = render_severity_badge(record_dict["highest_severity"])
    st.markdown(
        f"### Audit Verdict &nbsp; {status_html} &nbsp; {sev_html}",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Audit ID: `{record_dict['audit_id']}` | Conversation ID: `{record_dict['conversation_id']}` "
        f"| Latency: `{record_dict['latency_ms']:.3f} ms` | Ruleset: `v{record_dict['ruleset_version']}` "
        f"| Engine Mode: `{record_dict['llm_status']}`"
    )
    st.write(record_dict["summary"])

    tab_v, tab_t, tab_inv, tab_json = st.tabs(
        [
            f"Violations ({record_dict['violation_count']})",
            f"Parsed Speaker Turns ({record_dict['turn_count']})",
            "Invariant Verification",
            "Auditable JSON Report",
        ]
    )
    with tab_v:
        render_violation_cards(record_dict.get("violations", []))
    with tab_t:
        render_transcript_turns(record_dict["transcript_text"])
    with tab_inv:
        inv_rows = [
            {"Invariant": k.replace("_", " ").title(), "Verified": "PASS" if v else "FAIL"}
            for k, v in record_dict.get("invariant_checks", {}).items()
        ]
        st.dataframe(pd.DataFrame(inv_rows), width="stretch", hide_index=True)
    with tab_json:
        report_json = json.dumps(record_dict, indent=2)
        st.download_button(
            "Download Auditable JSON Report",
            data=report_json,
            file_name=f"{record_dict['audit_id']}.json",
            mime="application/json",
        )
        st.json(record_dict)


def page_audit_history() -> None:
    render_page_header(
        "Audit History",
        "Searchable ledger of persisted conversation audits with drill-down inspection.",
    )
    db = get_db()

    f1, f2, f3 = st.columns([2, 1, 1])
    with f1:
        search = st.text_input(
            "Search by Audit ID, Conversation ID, or Transcript Keywords",
            placeholder="e.g., SAMPLE-02, AUD-, guaranteed...",
        )
    with f2:
        status_filter = st.selectbox(
            "Compliance Status",
            ["ALL", "NON_COMPLIANT", "COMPLIANT"],
        )
    with f3:
        sev_filter = st.selectbox(
            "Highest Severity",
            ["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW", "NONE"],
        )

    audits = db.list_audits(
        search=search or None,
        compliance_status=status_filter,
        highest_severity=sev_filter,
        limit=300,
    )

    if not audits:
        st.info("No audit records match the current filters.")
        return

    df = pd.DataFrame(audits)
    df["latency_ms"] = df["latency_ms"].map(lambda x: round(float(x), 3))
    display_cols = [
        "audit_id",
        "conversation_id",
        "created_at",
        "compliance_status",
        "violation_count",
        "highest_severity",
        "latency_ms",
        "source_name",
    ]
    st.dataframe(df[display_cols], width="stretch", hide_index=True)

    st.subheader("Inspect Individual Audit Record")
    audit_options = [
        f"{a['audit_id']} | {a['conversation_id']} | {a['compliance_status']} ({a['highest_severity']})"
        for a in audits
    ]
    selected = st.selectbox("Select Audit Record", range(len(audit_options)), format_func=lambda i: audit_options[i])
    full_record = db.get_audit(audits[selected]["audit_id"])
    if full_record:
        col_meta, col_del = st.columns([5, 1])
        with col_meta:
            st.markdown(
                f"{render_status_badge(full_record['compliance_status'])} "
                f"{render_severity_badge(full_record['highest_severity'])} "
                f"&nbsp; <strong>{html.escape(full_record['conversation_id'])}</strong>",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Audit ID: `{full_record['audit_id']}` | Timestamp: `{full_record['created_at']}` "
                f"| SHA-256: `{full_record['transcript_hash'][:16]}...`"
            )
        with col_del:
            if st.button("Delete Record"):
                db.delete_audit(full_record["audit_id"])
                st.rerun()

        st.write(full_record["summary"])
        c_t, c_v = st.columns(2)
        with c_t:
            st.markdown("**Conversation Transcript**")
            render_transcript_turns(full_record["transcript_text"])
        with c_v:
            st.markdown(f"**Detected Violations ({full_record['violation_count']})**")
            render_violation_cards(full_record.get("violations", []))


def page_violation_explorer() -> None:
    render_page_header(
        "Violation Explorer",
        "Cross-conversation forensic explorer filtered by severity, policy category, compliance status, and date.",
    )
    db = get_db()

    f1, f2, f3, f4, f5 = st.columns([1, 1.5, 1, 1, 1])
    with f1:
        sev = st.selectbox("Severity", ["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"])
    with f2:
        cat = st.selectbox(
            "Policy Category",
            ["ALL"] + [c.value for c in PolicyCategory],
        )
    with f3:
        comp = st.selectbox("Compliance Status", ["ALL", "NON_COMPLIANT", "COMPLIANT"])
    with f4:
        start_d = st.date_input("From Date", value=date(2025, 1, 1))
    with f5:
        end_d = st.date_input("To Date", value=date.today())

    rows = db.list_violations(
        severity=sev,
        category=cat,
        compliance_status=comp,
        start_date=start_d.isoformat() if start_d else None,
        end_date=end_d.isoformat() if end_d else None,
        limit=500,
    )

    st.markdown(f"**Matching Violations:** `{len(rows)}`")
    if not rows:
        st.info("No violations match the selected filters.")
        return

    df = pd.DataFrame(rows)
    st.download_button(
        "Export Filtered Violations (CSV)",
        data=df.to_csv(index=False),
        file_name="voiceguard_violations.csv",
        mime="text/csv",
    )

    st.dataframe(
        df[
            [
                "violation_id",
                "audit_id",
                "conversation_id",
                "severity",
                "category",
                "rule_id",
                "speaker",
                "turn_index",
                "evidence",
                "recommended_action",
                "created_at",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    with st.expander("Detailed Evidence & Corrective Actions", expanded=True):
        render_violation_cards(rows[:25])


def page_evaluation_benchmarks(use_llm: bool, api_key: str) -> None:
    render_page_header(
        "Sample Evaluation Suite & Empirical Benchmarks",
        "Validate precision, recall, F1, and measured latency across 16 labelled scenarios.",
    )
    samples = load_samples()
    auditor = get_auditor()

    c_run, c_persist = st.columns([1.2, 1.8])
    with c_run:
        persist_eval = st.checkbox("Persist evaluation run to SQLite audit history", value=False)
        run_eval = st.button("Run 16-Sample Evaluation Suite", type="primary")
    with c_persist:
        st.caption(
            f"Loaded `{len(samples)}` labelled test conversations covering all 6 policy categories, "
            "negations, speaker attribution, masked PII, refusals, and prompt injections."
        )

    if run_eval or "last_eval_report" not in st.session_state:
        with st.spinner("Evaluating sample suite..."):
            report = auditor.evaluate_sample_suite(
                samples,
                persist=persist_eval,
                use_llm=use_llm,
                api_key=api_key or None,
            )
            st.session_state["last_eval_report"] = report

    report = st.session_state["last_eval_report"]

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_kpi_card("Accuracy", f"{report['accuracy'] * 100:.1f}%", f"{report['total_samples']} samples")
    with m2:
        render_kpi_card("Precision", f"{report['precision'] * 100:.1f}%", "Non-compliant detection")
    with m3:
        render_kpi_card("Recall", f"{report['recall'] * 100:.1f}%", "Violation capture rate")
    with m4:
        render_kpi_card("F1 Score", f"{report['f1_score'] * 100:.1f}%", f"Cat Recall: {report['category_recall']*100:.1f}%")
    with m5:
        render_kpi_card(
            "Suite Avg Latency",
            f"{report['avg_latency_ms']:.3f} ms",
            f"P95: {report['p95_latency_ms']:.3f} ms",
        )

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    eval_df = pd.DataFrame(report["results"])
    if not eval_df.empty:
        eval_df["expected_categories"] = eval_df["expected_categories"].map(lambda x: ", ".join(x) or "None")
        eval_df["detected_categories"] = eval_df["detected_categories"].map(lambda x: ", ".join(x) or "None")
        st.dataframe(
            eval_df[
                [
                    "sample_id",
                    "scenario_type",
                    "expected_compliant",
                    "predicted_compliant",
                    "compliance_match",
                    "category_match",
                    "highest_severity",
                    "latency_ms",
                    "detected_categories",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    st.markdown("---")
    st.subheader("Live Engine Throughput Benchmark (Measured Local Prototype)")
    b1, b2 = st.columns([1, 3])
    with b1:
        iters = st.slider("Benchmark Iterations", min_value=100, max_value=2000, value=400, step=100)
        run_bench = st.button("Run Latency Benchmark")
    with b2:
        st.caption(
            "Measures pure deterministic Python rule evaluation latency on this machine (excluding network/UI overhead). "
            "Clearly separated from theoretical distributed production targets."
        )

    if run_bench:
        transcripts = [s["transcript"] for s in samples]
        bench = auditor.run_throughput_benchmark(transcripts, iterations=iters)
        st.session_state["last_bench"] = bench

    bench = st.session_state.get("last_bench")
    if bench:
        bc1, bc2, bc3, bc4 = st.columns(4)
        with bc1:
            render_kpi_card("Avg Latency", f"{bench['avg_latency_ms']:.3f} ms", f"{bench['iterations']} calls")
        with bc2:
            render_kpi_card("P50 Latency", f"{bench['p50_latency_ms']:.3f} ms", "Median")
        with bc3:
            render_kpi_card("P95 Latency", f"{bench['p95_latency_ms']:.3f} ms", f"Max: {bench['max_latency_ms']:.3f} ms")
        with bc4:
            render_kpi_card("Measured Throughput", f"{bench['throughput_calls_per_sec']:,.0f} / sec", "Single-process Python")

    with st.expander("Target 100,000 Calls/Day Architecture & Rule Catalog"):
        st.markdown(
            """
            **Target Production Scaling Blueprint (Theoretical Architecture — Not Claimed on Local SQLite):**
            - **100,000 calls/day** averages ~1.16 calls/sec (and ~10–25 calls/sec during peak banking hours).
            - **Ingestion Tier:** Voice transcripts streamed into **Kafka / RabbitMQ** partitioned by `conversation_id` with idempotency keys (`transcript_hash + ruleset_version`).
            - **Stateless Worker Pool:** Horizontally scaled Python worker processes running the deterministic `SafetyEngine` first (<1 ms/call) and asynchronously invoking optional LLM semantic checks only on flagged/sampled calls.
            - **Storage Tier:** **PostgreSQL** (partitioned by `created_at` month, indexed on `conversation_id`, `severity`, `category`) replacing local SQLite for multi-writer concurrency.
            """
        )
        st.dataframe(pd.DataFrame(RULE_CATALOG), width="stretch", hide_index=True)


def main() -> None:
    _inject_fintech_styles()
    bootstrap_initial_samples_if_empty()

    with st.sidebar:
        st.markdown("## 🛡️ VoiceGuard AI")
        st.caption(f"v{__version__} · Ruleset v{__ruleset_version__}")

        page = st.radio(
            "Navigation",
            [
                "Executive Dashboard",
                "Conversation Auditor",
                "Audit History",
                "Violation Explorer",
                "Sample Suite & Benchmarks",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown(
            """
            <div class="vg-sidebar-pill">
                <strong>Deterministic Engine:</strong> ACTIVE<br/>
                <span style="color:#065F46;">Works 100% offline with zero API keys.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Optional Gemini Semantic Layer"):
            use_llm = st.checkbox("Enable supplementary Gemini analysis", value=False)
            env_present = bool(os.environ.get("GEMINI_API_KEY", "").strip())
            api_key_input = st.text_input(
                "GEMINI_API_KEY (optional)",
                type="password",
                placeholder="Using env key" if env_present else "Leave blank for deterministic mode",
            )
            st.caption("Invariant 7: LLM output can never override deterministic critical violations.")

        st.markdown("---")
        st.markdown("**Database Controls**")
        col_seed, col_wipe = st.columns(2)
        with col_seed:
            if st.button("Seed Samples", width="stretch"):
                samples = load_samples()
                get_auditor().evaluate_sample_suite(samples, persist=True, use_llm=False)
                st.session_state["skip_auto_seed"] = False
                st.rerun()
        with col_wipe:
            if st.button("Clear DB", width="stretch"):
                get_db().clear_all()
                st.session_state["skip_auto_seed"] = True
                st.session_state.pop("last_audit_record", None)
                st.rerun()

    if page == "Executive Dashboard":
        page_executive_dashboard()
    elif page == "Conversation Auditor":
        page_conversation_auditor(use_llm=use_llm, api_key=api_key_input)
    elif page == "Audit History":
        page_audit_history()
    elif page == "Violation Explorer":
        page_violation_explorer()
    else:
        page_evaluation_benchmarks(use_llm=use_llm, api_key=api_key_input)


if __name__ == "__main__":
    main()

