"""
AI Study Pack Generator — Streamlit application

Run:
    pip install -r requirements.txt
    streamlit run app.py

Configure GROQ_API_KEY in Streamlit Secrets or as an environment variable.
"""

import os
import re
from io import BytesIO
from datetime import datetime
from typing import Any, Dict

import streamlit as st

from ai_workflow import DEFAULT_MODEL, run_study_workflow

APP_TITLE = "AI Study Pack Generator"


def get_api_key(user_key: str = "") -> str:
    """Get the key from user input, environment, or Streamlit Secrets."""
    if user_key and user_key.strip():
        return user_key.strip()

    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key

    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return ""


# ============================================================
# 4. EXPORT HELPERS
# ============================================================

def pack_to_markdown(pack: Dict[str, Any], profile: Dict[str, Any]) -> str:
    lines = [
        f"# {pack.get('title', 'AI Study Pack')}",
        f"**Subject:** {profile.get('subject', '')}",
        f"**Topic:** {profile.get('topic', '') or 'General'}",
        f"**Level:** {profile.get('level', '')}",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Learning objectives",
    ]
    lines.extend(f"- {x}" for x in pack.get("learning_objectives", []))
    lines += ["", "## Study plan"]
    plan = pack.get("study_plan", {})
    for module in plan.get("modules", []):
        lines.append(
            f"### Module {module.get('module_number', '')}: {module.get('module_title', '')}"
        )
        lines.extend(f"- {topic}" for topic in module.get("topics", []))
        lines.append(f"Estimated hours: {module.get('estimated_hours', 'N/A')}")
    lines += ["", "## Study notes", pack.get("study_notes_markdown", ""), "",
              "## Key takeaways"]
    lines.extend(f"- {x}" for x in pack.get("key_takeaways", []))
    lines += ["", "## Flashcards"]
    for i, card in enumerate(pack.get("flashcards", []), 1):
        lines += [f"### Card {i}", f"**Q:** {card.get('front', '')}",
                  f"**A:** {card.get('back', '')}", ""]
    lines += ["## Multiple-choice questions"]
    for i, item in enumerate(pack.get("mcqs", []), 1):
        lines.append(f"### {i}. {item.get('question', '')}")
        lines.extend(f"- {option}" for option in item.get("options", []))
        lines += [
            f"**Answer:** {item.get('answer', '')}",
            f"**Explanation:** {item.get('explanation', '')}", ""
        ]
    lines += ["## Short-answer questions"]
    for i, item in enumerate(pack.get("short_questions", []), 1):
        lines += [
            f"### {i}. {item.get('question', '')}",
            f"**Model answer:** {item.get('model_answer', '')}", ""
        ]
    lines += ["## Quick revision summary", pack.get("quick_revision_summary", ""),
              "", "## Revision tips"]
    lines.extend(f"- {x}" for x in pack.get("revision_tips", []))
    lines += ["", "## Refinement notes"]
    lines.extend(f"- {x}" for x in pack.get("refinement_notes", []))
    return "\n".join(lines)


def pack_to_pdf(pack: Dict[str, Any], profile: Dict[str, Any]) -> bytes:
    """Build a simple, readable PDF using ReportLab Platypus."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from xml.sax.saxutils import escape

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=17 * mm, bottomMargin=17 * mm
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="PackHeading", parent=styles["Heading1"], spaceBefore=12))
    styles.add(ParagraphStyle(name="PackBody", parent=styles["BodyText"], fontSize=9, leading=13))
    story = [
        Paragraph(escape(pack.get("title", "AI Study Pack")), styles["Title"]),
        Paragraph(
            f"Subject: {escape(profile.get('subject', ''))} | "
            f"Level: {escape(profile.get('level', ''))}",
            styles["PackBody"]
        ),
        Spacer(1, 10),
    ]

    def add_section(title, text):
        story.append(Paragraph(escape(title), styles["PackHeading"]))
        for paragraph in str(text or "").splitlines():
            if paragraph.strip():
                story.append(Paragraph(escape(paragraph), styles["PackBody"]))

    add_section("Learning objectives", "\n".join(
        "- " + str(x) for x in pack.get("learning_objectives", [])
    ))
    plan = pack.get("study_plan", {})
    add_section("Study plan", "\n".join(
        f"Module {m.get('module_number', '')}: {m.get('module_title', '')} — "
        + ", ".join(m.get("topics", []))
        for m in plan.get("modules", [])
    ))
    add_section("Study notes", pack.get("study_notes_markdown", ""))
    add_section("Key takeaways", "\n".join(
        "- " + str(x) for x in pack.get("key_takeaways", [])
    ))
    add_section("Flashcards", "\n".join(
        f"Q: {c.get('front', '')}\nA: {c.get('back', '')}"
        for c in pack.get("flashcards", [])
    ))
    add_section("Multiple-choice questions", "\n".join(
        f"{i}. {q.get('question', '')}\n"
        + "\n".join(q.get("options", []))
        + f"\nAnswer: {q.get('answer', '')}. {q.get('explanation', '')}"
        for i, q in enumerate(pack.get("mcqs", []), 1)
    ))
    add_section("Short-answer questions", "\n".join(
        f"{i}. {q.get('question', '')}\nModel answer: {q.get('model_answer', '')}"
        for i, q in enumerate(pack.get("short_questions", []), 1)
    ))
    add_section("Quick revision summary", pack.get("quick_revision_summary", ""))
    add_section("Revision tips", "\n".join(
        "- " + str(x) for x in pack.get("revision_tips", [])
    ))
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ============================================================
# 5. STREAMLIT USER INTERFACE
# ============================================================

def render_workflow_status(context):
    names = ["Planning", "Context generation", "Assessment", "Review", "Refinement"]
    st.subheader("AI workflow progress")
    cols = st.columns(5)
    for col, name in zip(cols, names):
        info = context.get("stage_status", {}).get(name, {})
        status = info.get("status", "waiting")
        icon = {"completed": "✅", "running": "🔄", "failed": "❌"}.get(status, "⏳")
        with col:
            st.metric(label=name, value=icon)
            if info.get("detail"):
                st.caption(info["detail"])


def render_final_pack(pack, profile):
    st.success("Your personalized study pack has been generated.")
    st.title(pack.get("title", "Your Study Pack"))

    tab_plan, tab_notes, tab_cards, tab_mcq, tab_short, tab_summary, tab_review = st.tabs(
        ["🗺️ Study Plan", "📝 Notes", "🃏 Flashcards", "✅ MCQs",
         "✍️ Short Questions", "📌 Summary", "🔍 Review"]
    )

    with tab_plan:
        plan = pack.get("study_plan", {})
        st.subheader(plan.get("plan_title", "Your learning roadmap"))
        for module in plan.get("modules", []):
            with st.expander(
                f"Module {module.get('module_number', '')}: {module.get('module_title', '')}",
                expanded=True
            ):
                st.write("**Topics**")
                for topic in module.get("topics", []):
                    st.write(f"- {topic}")
                st.caption(f"Estimated study time: {module.get('estimated_hours', 'N/A')} hours")
        st.write("**Recommended study methods**")
        for method in plan.get("recommended_study_method", []):
            st.write(f"- {method}")
        st.write("**Milestones**")
        for milestone in plan.get("milestones", []):
            st.write(f"- {milestone}")

    with tab_notes:
        st.markdown(pack.get("study_notes_markdown", ""))
        for module in pack.get("module_explanations", []):
            with st.expander(module.get("module_title", "Module explanation")):
                st.write(module.get("explanation", ""))
                if module.get("worked_example"):
                    st.write("**Worked example**")
                    st.write(module["worked_example"])
                if module.get("common_mistakes"):
                    st.write("**Common mistakes**")
                    for mistake in module["common_mistakes"]:
                        st.write(f"- {mistake}")

    with tab_cards:
        for i, card in enumerate(pack.get("flashcards", []), 1):
            with st.expander(f"Flashcard {i}: {card.get('front', '')}"):
                st.write(card.get("back", ""))

    with tab_mcq:
        for i, question in enumerate(pack.get("mcqs", []), 1):
            st.markdown(f"**{i}. {question.get('question', '')}**")
            options = question.get("options", [])
            st.radio(
                "Choose an answer",
                options,
                index=None,
                key=f"answer_{i}_{st.session_state.get('workflow_run_id', 'run')}",
                label_visibility="collapsed"
            )
            with st.expander("Reveal correct answer and explanation"):
                st.success(f"Correct answer: {question.get('answer', '')}")
                st.write(question.get("explanation", ""))
            st.divider()

    with tab_short:
        for i, question in enumerate(pack.get("short_questions", []), 1):
            with st.expander(f"{i}. {question.get('question', '')}"):
                st.write("**Model answer**")
                st.write(question.get("model_answer", ""))

    with tab_summary:
        st.markdown("### Learning objectives")
        for objective in pack.get("learning_objectives", []):
            st.write(f"- {objective}")
        st.markdown("### Key takeaways")
        for item in pack.get("key_takeaways", []):
            st.write(f"- {item}")
        st.markdown("### Quick revision summary")
        st.write(pack.get("quick_revision_summary", ""))
        st.markdown("### Revision tips")
        for tip in pack.get("revision_tips", []):
            st.write(f"- {tip}")

    with tab_review:
        review = st.session_state.get("workflow_context", {}).get("review_report", {})
        st.metric("Review quality score", f"{review.get('quality_score', 'N/A')}/100")
        st.write(review.get("review_summary", ""))
        st.write("**Review strengths**")
        for strength in review.get("strengths", []):
            st.write(f"- {strength}")
        st.write("**Issues identified**")
        issues = review.get("issues", [])
        if not issues:
            st.success("The reviewer did not identify material issues.")
        for issue in issues:
            st.warning(
                f"{issue.get('severity', 'review').upper()} · "
                f"{issue.get('section', 'section')}: {issue.get('problem', '')}"
            )
            st.caption(f"Recommended fix: {issue.get('recommended_fix', '')}")
        st.caption(
            "The review is an AI-generated quality check, not independent verification "
            "against authoritative external sources."
        )

    st.divider()
    st.subheader("Download your study pack")
    markdown_bytes = pack_to_markdown(pack, profile).encode("utf-8")
    try:
        pdf_bytes = pack_to_pdf(pack, profile)
        pdf_error = None
    except Exception as exc:
        pdf_bytes = None
        pdf_error = str(exc)

    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", profile.get("subject", "study_pack"))[:45]
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "⬇️ Download Markdown",
            data=markdown_bytes,
            file_name=f"{safe_name}_study_pack.md",
            mime="text/markdown",
            use_container_width=True
        )
    with col2:
        if pdf_bytes:
            st.download_button(
                "⬇️ Download PDF",
                data=pdf_bytes,
                file_name=f"{safe_name}_study_pack.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        else:
            st.error(f"PDF generation failed: {pdf_error}")


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="📚", layout="wide")
    st.title("📚 AI Study Pack Generator")
    st.caption(
        "A five-stage AI workflow: planning → context generation → assessment "
        "→ review → refinement."
    )

    with st.sidebar:
        st.header("1. Learner profile")
        subject = st.text_input("Subject", placeholder="e.g. Python Programming")
        topic = st.text_input("Specific topic (optional)", placeholder="e.g. OOP and classes")
        level = st.selectbox("Current knowledge level", ["Beginner", "Intermediate", "Advanced"])
        audience = st.text_input("Target audience (optional)", placeholder="e.g. University student")
        language = st.selectbox("Study pack language", ["English", "Urdu", "Spanish", "French", "Arabic"])
        goal = st.text_area("Learning goal", placeholder="e.g. Prepare for an exam or build practical skills")
        duration = st.selectbox(
            "Target completion period",
            ["1 week", "2 weeks", "1 month", "2 months", "3 months", "6 months", "Flexible"]
        )
        hours_per_week = st.slider("Study hours available per week", 1, 40, 7)
        notes_detail = st.select_slider(
            "Notes detail", options=["Concise", "Detailed", "Very detailed"], value="Detailed"
        )

        st.header("2. Assessment settings")
        flashcard_count = st.slider("Flashcards", 5, 25, 10)
        mcq_count = st.slider("Multiple-choice questions", 5, 25, 10)
        short_count = st.slider("Short-answer questions", 3, 15, 5)

        st.header("3. API configuration")
        api_key_input = st.text_input(
            "Groq API key (optional if set in Secrets)",
            type="password",
            help="The key is not included in exported files or displayed in the app."
        )
        st.caption(f"Model: {DEFAULT_MODEL}")

        generate_button = st.button(
            "🚀 Generate Study Pack", type="primary", use_container_width=True
        )

    if generate_button:
        if not subject.strip():
            st.error("Please enter a subject before starting the workflow.")
        else:
            api_key = get_api_key(api_key_input)
            if not api_key:
                st.error(
                    "Groq API key not found. Add it in the sidebar or configure "
                    "GROQ_API_KEY in Streamlit Secrets."
                )
            else:
                profile = {
                    "subject": subject.strip(),
                    "topic": topic.strip(),
                    "level": level,
                    "audience": audience.strip(),
                    "language": language,
                    "goal": goal.strip(),
                    "duration": duration,
                    "hours_per_week": hours_per_week,
                    "notes_detail": notes_detail,
                    "flashcard_count": flashcard_count,
                    "mcq_count": mcq_count,
                    "short_count": short_count,
                }
                st.session_state.pop("final_pack", None)
                st.session_state["workflow_context"] = {
                    "learner_profile": profile,
                    "stage_status": {},
                }
                st.session_state["workflow_run_id"] = datetime.now().strftime("%Y%m%d%H%M%S")

                progress = st.progress(0)
                status_text = st.empty()
                workflow_area = st.container()
                stage_order = [
                    "Planning", "Context generation", "Assessment", "Review", "Refinement"
                ]

                def update_progress(stage_name, status, snapshot):
                    st.session_state["workflow_context"] = snapshot
                    index = stage_order.index(stage_name)
                    if status == "completed":
                        progress.progress((index + 1) / len(stage_order))
                        status_text.info(f"Completed: {stage_name}")
                    elif status == "running":
                        progress.progress(index / len(stage_order))
                        status_text.info(f"Running: {stage_name}...")
                    elif status == "failed":
                        status_text.error(f"Failed: {stage_name}")

                try:
                    with st.spinner("AI agents are working through the study-pack workflow..."):
                        workflow_context = run_study_workflow(
                            profile, api_key, progress_callback=update_progress
                        )
                    st.session_state["workflow_context"] = workflow_context
                    st.session_state["final_pack"] = workflow_context["final_pack"]
                    progress.progress(1.0)
                    status_text.success("All five workflow stages completed.")
                except Exception as exc:
                    st.session_state["workflow_error"] = str(exc)
                    st.error(str(exc))
                    st.info(
                        "The workflow stopped safely. Completed stage outputs are retained "
                        "in this session for inspection. Correct the issue and run again."
                    )

    context = st.session_state.get("workflow_context")
    if context:
        render_workflow_status(context)
        with st.expander("Inspect workflow context and stage outputs"):
            st.json(context, expanded=False)

    final_pack = st.session_state.get("final_pack")
    if final_pack:
        profile = st.session_state.get("workflow_context", {}).get("learner_profile", {})
        render_final_pack(final_pack, profile)
    else:
        st.info(
            "Enter your learning preferences in the sidebar and select **Generate Study Pack**. "
            "The five AI stages will run in sequence."
        )
        st.markdown(
            "### What the workflow creates\n"
            "- A personalized learning roadmap based on your available study time\n"
            "- Structured explanations, examples, and detailed notes\n"
            "- Flashcards, MCQs, and short-answer practice\n"
            "- An AI quality review with identified issues\n"
            "- A refined final pack with PDF and Markdown export"
        )


if __name__ == "__main__":
    main()
