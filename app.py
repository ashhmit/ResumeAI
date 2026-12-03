import html
import io
from datetime import datetime
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from analyzer import analyze_resume

load_dotenv()
st.set_page_config(page_title="ResumeAI", page_icon="📄", layout="centered")

# Colours use transparency and inherited text, so light and dark themes both work.
STYLE = """
<style>
.block-container {max-width: 860px; padding-top: 3.5rem; padding-bottom: 3rem;}
#MainMenu, footer, .stDeployButton {display: none;}
.title {font-size: 1.7rem; font-weight: 700; letter-spacing: -.02em;}
.subtitle {opacity: .65; margin-top: .15rem;}
.ats {border: 1px solid rgba(128,128,128,.28); border-radius: 10px; padding: 1.75rem; text-align: center;}
.ats .label {font-size: .8rem; font-weight: 600; letter-spacing: .1em; opacity: .65;}
.ats .value {font-size: 4.5rem; font-weight: 700; line-height: 1.15;}
.ats .value span {font-size: 1.3rem; font-weight: 500; opacity: .45;}
.ats .verdict {font-weight: 600; font-size: 1.05rem;}
.ats .note {font-size: .82rem; opacity: .6; margin-top: .5rem;}
table.grid {width: 100%; border-collapse: collapse; font-size: .92rem;}
table.grid th {text-align: left; font-weight: 600; opacity: .65;}
table.grid th, table.grid td {padding: .6rem .5rem; border: 0; border-bottom: 1px solid rgba(128,128,128,.22);}
table.grid .num {text-align: right;}
.tag {display: inline-block; border: 1px solid; border-radius: 6px; padding: .18rem .65rem;
      margin: 0 .35rem .45rem 0; font-size: .85rem;}
.good {color: #16a368; border-color: rgba(22,163,104,.45);}
.warn {color: #d97706; border-color: rgba(217,119,6,.45);}
.bad  {color: #e5484d; border-color: rgba(229,72,77,.45);}
.info {border-color: rgba(128,128,128,.35);}
</style>
"""


# ---------------------------------------------------------------- helpers
def esc(value: Any) -> str:
    return html.escape(str(value))


def plain(value: Any) -> str:
    """Show resume or job text literally instead of as Markdown."""
    return "".join("\\" + c if c in "\\`*_[]<>#$~|" else c for c in str(value))


def label(value: Any) -> str:
    return str(getattr(value, "value", value)).replace("_", " ").title()


def verdict(score: float):
    if score >= 80:
        return "Excellent match", "#16a368", "good"
    if score >= 60:
        return "Good match", "#d97706", "warn"
    return "Needs improvement", "#e5484d", "bad"


def tags(items: List[str], kind: str = "info", empty: str = "None") -> None:
    if not items:
        st.caption(empty)
        return
    st.html("".join(f'<span class="tag {kind}">{esc(i)}</span>' for i in items))


def bullets(items: List[str], empty: str) -> None:
    if items:
        st.markdown("\n".join(f"- {plain(i)}" for i in items))
    else:
        st.caption(empty)


def validate_pdf(data: bytes) -> Optional[str]:
    if len(data) > 10 * 1024 * 1024:
        return "The file is larger than 10 MB."
    if not data.startswith(b"%PDF"):
        return "This is not a valid PDF file."
    return None


def extract_text(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    except Exception as exc:
        raise ValueError(f"Could not read the PDF: {exc}") from exc


def build_report(result: Dict) -> str:
    lines = [
        "RESUMEAI - ATS ANALYSIS REPORT",
        f"Generated: {datetime.now():%d %b %Y, %H:%M}",
        f"ATS score: {result.get('overall_score', 0)}/100",
        "This is an estimate, not an employer's ATS score.",
        "",
        "SCORE BREAKDOWN",
    ]
    for c in result.get("category_scores", []):
        lines.append(f"- {c.get('category')}: {c.get('score', 0)}/100 (weight {round(c.get('weight', 0) * 100)}%)")
    skills = result.get("skill_gap", {})
    keywords = result.get("keywords", {})
    sections = [
        ("Matching skills", skills.get("matching")),
        ("Partial skills", skills.get("partial")),
        ("Missing skills", skills.get("missing")),
        ("Keywords found", keywords.get("present")),
        ("Keywords missing", keywords.get("missing")),
        ("Strengths", result.get("strengths")),
        ("Weaknesses", result.get("weaknesses")),
        ("Recommendations", result.get("suggestions")),
    ]
    for title, items in sections:
        lines += ["", title.upper()] + [f"- {i}" for i in (items or ["None"])]
    if result.get("improvements"):
        lines += ["", "SUGGESTED REWRITES"]
        for item in result["improvements"]:
            lines += [f"- Original: {item.get('original', '')}", f"  Improved: {item.get('improved', '')}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- input page
def store_upload() -> None:
    file = st.session_state.get("uploader")
    st.session_state.file_data = file.getvalue() if file else None
    st.session_state.file_name = file.name if file else ""


def input_page() -> None:
    state = st.session_state
    with st.container(border=True):
        st.markdown("**Resume (PDF)**")
        st.file_uploader("Resume", type=["pdf"], key="uploader", on_change=store_upload,
                         label_visibility="collapsed")
        if state.file_data and not state.get("uploader"):
            st.caption(f"Using previous file: {plain(state.file_name)}. Upload another to replace it.")

    with st.container(border=True):
        st.markdown("**Job description**")
        jd = st.text_area("Job description", value=state.job_description, height=220,
                          placeholder="Paste the complete job description", label_visibility="collapsed")

    if not st.button("Check ATS score", type="primary"):
        return
    state.job_description = jd
    if not state.file_data:
        st.error("Upload your resume as a PDF.")
        return
    if not jd.strip():
        st.error("Paste the job description.")
        return
    error = validate_pdf(state.file_data)
    if error:
        st.error(error)
        return
    try:
        with st.spinner("Analyzing your resume"):
            text = extract_text(state.file_data)
            if not text:
                st.error("No text found. The PDF may be a scanned image.")
                return
            state.result = analyze_resume(text, jd)
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        return
    st.rerun()


# ---------------------------------------------------------------- results page
def score_card(result: Dict) -> None:
    score = result.get("overall_score", 0)
    text, color, _ = verdict(score)
    st.html(f'<div class="ats"><div class="label">ATS SCORE</div>'
            f'<div class="value" style="color:{color}">{esc(score)}<span> / 100</span></div>'
            f'<div class="verdict">{text}</div>'
            f'<div class="note">An estimate of resume and job match, not an employer\'s ATS score.</div></div>')


def overview_tab(result: Dict) -> None:
    rows = ""
    for c in result.get("category_scores", []):
        score = c.get("score", 0)
        rows += (f'<tr><td>{esc(c.get("category", ""))}</td>'
                 f'<td class="num">{round(c.get("weight", 0) * 100)}%</td>'
                 f'<td class="num"><span class="tag {verdict(score)[2]}" style="margin:0">{esc(score)}/100</span></td></tr>')
    st.markdown("#### Score breakdown")
    if rows:
        st.html(f'<table class="grid"><tr><th>Category</th><th class="num">Weight</th>'
                f'<th class="num">Score</th></tr>{rows}</table>')
    if result.get("explanation"):
        st.caption(plain(result["explanation"]))
    st.markdown("#### Strengths")
    bullets(result.get("strengths", []), "No specific strengths identified.")
    st.markdown("#### Weaknesses")
    bullets(result.get("weaknesses", []), "No major weaknesses identified.")
    st.markdown("#### Recommendations")
    bullets(result.get("suggestions", []), "No recommendations.")


def skills_tab(result: Dict) -> None:
    data = result.get("skill_gap", {})
    groups = [("Matching", "matching", "good"), ("Partial", "partial", "warn"), ("Missing", "missing", "bad")]
    for column, (title, key, _) in zip(st.columns(3), groups):
        column.metric(title, len(data.get(key, [])))
    if "match_percentage" in data:
        st.caption(f"Skill match: {data['match_percentage']:.0f}%")
    for title, key, kind in groups:
        st.markdown(f"#### {title} skills")
        tags(data.get(key, []), kind)
        details = data.get(f"{key}_details", [])
        if details:
            with st.expander(f"{title} skill details"):
                for item in details:
                    st.markdown(f"**{plain(item.get('skill_name', 'Skill'))}** · {label(item.get('importance', 'medium'))}")
                    for caption, field in (("", "explanation"), ("Resume: ", "resume_evidence"),
                                           ("Job: ", "jd_evidence"), ("Next step: ", "recommended_action")):
                        if item.get(field):
                            st.caption(caption + plain(item[field]))
    st.markdown("#### Technical skills in your resume")
    tags(data.get("technical", []))
    st.markdown("#### Soft skills in your resume")
    tags(data.get("soft", []))
    if data.get("learning_suggestions"):
        st.markdown("#### Learning suggestions")
        bullets(data["learning_suggestions"], "")


def improvements_tab(result: Dict) -> None:
    details = result.get("improvement_details", [])
    rewrites = result.get("improvements", [])
    if not details and not rewrites:
        st.info("No improvements were suggested.")
        return
    st.caption("Check that every suggestion is true before adding it to your resume.")
    if details:
        st.markdown("#### Priorities")
        for item in details:
            priority = label(item.get("priority", "medium"))
            with st.expander(f"{priority}: {item.get('problem', 'Improvement')}", expanded=priority == "High"):
                st.markdown(plain(item.get("why_it_matters", "")))
                if item.get("resume_evidence"):
                    st.caption(f"Evidence: {plain(item['resume_evidence'])}")
                st.markdown(f"**Action:** {plain(item.get('recommended_action', ''))}")
                if item.get("example_improvement"):
                    st.info(plain(item["example_improvement"]))
    if rewrites:
        st.markdown("#### Suggested rewrites")
        for item in rewrites:
            with st.container(border=True):
                st.caption(f"{label(item.get('area', 'general'))} · Original")
                st.markdown(plain(item.get("original", "")))
                st.caption("Suggested (use the copy icon)")
                st.code(item.get("improved", ""), language=None, wrap_lines=True)


def keywords_tab(result: Dict) -> None:
    data = result.get("keywords", {})
    first, second, third = st.columns(3)
    first.metric("Found", len(data.get("present", [])))
    second.metric("Missing", len(data.get("missing", [])))
    third.metric("Match", f"{data.get('match_percentage', 0):.0f}%")
    for title, key, kind in (("Missing keywords", "missing", "bad"), ("Found keywords", "present", "good"),
                             ("Related terms", "related", "warn")):
        if key == "related" and not data.get(key):
            continue
        st.markdown(f"#### {title}")
        tags(data.get(key, []), kind)
    if data.get("placement_suggestions"):
        st.markdown("#### Where to add them")
        bullets(data["placement_suggestions"], "")
    details = data.get("found_details", []) + data.get("related_details", []) + data.get("missing_details", [])
    if details:
        with st.expander("Keyword evidence and recommendations"):
            for item in details:
                st.markdown(f"**{plain(item.get('keyword', ''))}** · {label(item.get('match_status', ''))}")
                for field in ("resume_evidence", "recommendation"):
                    if item.get(field):
                        st.caption(plain(item[field]))
    st.caption("Only add keywords that honestly describe your experience.")


def results_page() -> None:
    result = st.session_state.result
    st.caption(plain(st.session_state.file_name))
    score_card(result)
    left, right = st.columns(2)
    if left.button("New analysis"):
        st.session_state.result = None
        st.rerun()
    right.download_button("Download report", build_report(result),
                          file_name="ats_report.txt", mime="text/plain")
    views = (("Overview", overview_tab), ("Skills", skills_tab),
             ("Improvements", improvements_tab), ("Keywords", keywords_tab))
    for tab, (_, view) in zip(st.tabs([name for name, _ in views]), views):
        with tab:
            view(result)


# ---------------------------------------------------------------- main
def main() -> None:
    for key, value in {"result": None, "file_data": None, "file_name": "", "job_description": ""}.items():
        st.session_state.setdefault(key, value)
    st.html(STYLE)
    st.html('<div class="title">ResumeAI</div>'
            '<div class="subtitle">Check your resume\'s ATS score against a job description.</div>')
    if st.session_state.result:
        results_page()
    else:
        input_page()


main()
