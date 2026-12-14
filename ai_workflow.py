"""
AI Study Pack Generator — AI workflow engine

Contains the five-stage Groq workflow:
1. Planning
2. Context generation
3. Assessment
4. Quality review
5. Refinement

The Streamlit interface is in app.py.
"""

import json
import re
import time
from datetime import datetime
from typing import Any, Dict

import os
from groq import Groq
from groq import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_STAGE_ATTEMPTS = 2


def extract_json(raw_text: str) -> Dict[str, Any]:
    """Parse JSON and tolerate accidental Markdown fences."""
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("The AI did not return a valid JSON object.")
        parsed = json.loads(cleaned[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("The AI response must be a JSON object.")
    return parsed


def groq_json_call(client: Groq, stage_name: str, system_prompt: str,
                   user_payload: Dict[str, Any], max_tokens: int = 5000) -> Dict[str, Any]:
    """Call Groq with bounded retries and stage-specific error messages."""
    last_error = None

    for attempt in range(1, MAX_STAGE_ATTEMPTS + 1):
        try:
            response = client.chat.completions.create(
                model=DEFAULT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(user_payload, ensure_ascii=False)
                    },
                ],
                temperature=0.25,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content
            return extract_json(content)

        except RateLimitError:
            last_error = "Groq rate limit reached. Wait and try again."
            if attempt < MAX_STAGE_ATTEMPTS:
                time.sleep(2)
        except APITimeoutError:
            last_error = "The request timed out. Try a smaller pack or try again."
            if attempt < MAX_STAGE_ATTEMPTS:
                time.sleep(1)
        except APIConnectionError:
            last_error = "Could not connect to Groq. Check your internet connection."
            if attempt < MAX_STAGE_ATTEMPTS:
                time.sleep(1)
        except APIStatusError as exc:
            status = getattr(exc, "status_code", "unknown")
            last_error = (
                f"Groq returned API status {status}. Check your API key, "
                "model availability, and account limits."
            )
            break
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = f"Invalid response from {stage_name}: {exc}"
            if attempt < MAX_STAGE_ATTEMPTS:
                time.sleep(1)
        except Exception as exc:
            last_error = f"{stage_name} failed ({type(exc).__name__})."
            break

    raise RuntimeError(f"{stage_name} error: {last_error}")


def require_keys(data: Dict[str, Any], keys, stage_name: str):
    missing = [key for key in keys if key not in data]
    if missing:
        raise ValueError(
            f"{stage_name} returned incomplete data. Missing: {', '.join(missing)}"
        )


def stage_status(context, stage, status, detail=""):
    context.setdefault("stage_status", {})
    context["stage_status"][stage] = {
        "status": status,
        "detail": detail,
        "updated_at": datetime.now().strftime("%H:%M:%S"),
    }


# ============================================================
# 2. AI WORKFLOW STAGES
# ============================================================

def planning_stage(client: Groq, context: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 1: convert learner profile into a sequenced learning plan."""
    system = """
You are the Planning Agent in a personalized learning workflow.
Analyze the learner profile and create a realistic, logically sequenced plan.
Return JSON only with:
{
  "plan_title": "...",
  "learner_profile_summary": "...",
  "assumed_prerequisites": ["..."],
  "learning_objectives": ["..."],
  "modules": [
    {
      "module_number": 1,
      "module_title": "...",
      "topics": ["..."],
      "estimated_hours": 2,
      "why_this_order": "..."
    }
  ],
  "recommended_study_method": ["..."],
  "milestones": ["..."],
  "scope_and_assumptions": ["..."]
}
Respect the learner's available time and target duration. Start with prerequisites
when appropriate. Do not promise mastery if the requested schedule is unrealistic;
state assumptions and suggest a realistic scope.
"""
    result = groq_json_call(
        client, "Planning stage", system,
        {"learner_profile": context["learner_profile"]},
        max_tokens=3500
    )
    require_keys(
        result,
        ["plan_title", "learning_objectives", "modules", "recommended_study_method"],
        "Planning stage"
    )
    if not isinstance(result["modules"], list) or not result["modules"]:
        raise ValueError("Planning stage did not create any learning modules.")
    return result


def context_generation_stage(client: Groq, context: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 2: create explanations and notes from the approved plan."""
    system = """
You are the Context Generation Agent.
Use the learner profile and supplied learning plan to create useful teaching
content. Follow the plan's module order and level. Return JSON only:
{
  "study_notes_markdown": "Detailed Markdown notes with headings per module.",
  "module_explanations": [
    {
      "module_title": "...",
      "core_concepts": ["..."],
      "explanation": "...",
      "worked_example": "...",
      "common_mistakes": ["..."]
    }
  ],
  "key_terms": [
    {"term": "...", "definition": "..."}
  ],
  "key_takeaways": ["..."],
  "quick_revision_summary": "..."
}
Be accurate, explain technical vocabulary, and include examples where useful.
Do not invent sources or citations. Keep explanations aligned with the plan.
"""
    result = groq_json_call(
        client, "Context generation stage", system,
        {
            "learner_profile": context["learner_profile"],
            "learning_plan": context["learning_plan"],
        },
        max_tokens=6500
    )
    require_keys(
        result,
        ["study_notes_markdown", "module_explanations",
         "key_takeaways", "quick_revision_summary"],
        "Context generation stage"
    )
    return result


def assessment_stage(client: Groq, context: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 3: assess the exact content taught in the context stage."""
    profile = context["learner_profile"]
    system = """
You are the Assessment Agent.
Generate assessments based ONLY on the supplied learning plan and study notes.
Return JSON only:
{
  "flashcards": [{"front": "...", "back": "..."}],
  "mcqs": [
    {
      "question": "...",
      "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
      "answer": "A",
      "explanation": "..."
    }
  ],
  "short_questions": [
    {"question": "...", "model_answer": "..."}
  ]
}
Rules:
- Exactly match the requested counts in the learner profile.
- MCQ answer must be A, B, C, or D and match one option.
- Make distractors plausible but unambiguously incorrect.
- Cover the planned modules proportionally.
- Do not test concepts absent from the provided notes.
- Keep the difficulty appropriate for the learner.
"""
    result = groq_json_call(
        client, "Assessment stage", system,
        {
            "learner_profile": profile,
            "learning_plan": context["learning_plan"],
            "study_context": context["study_context"],
        },
        max_tokens=5000
    )
    require_keys(result, ["flashcards", "mcqs", "short_questions"], "Assessment stage")
    return result


def review_stage(client: Groq, context: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 4: inspect coverage, consistency, level, and assessment quality."""
    system = """
You are the Quality Review Agent. Review the entire study pack as a strict
educational editor. Do not rewrite the pack yet. Return JSON only:
{
  "overall_status": "pass" or "needs_revision",
  "quality_score": 0,
  "coverage_check": "assessment of plan coverage",
  "level_alignment": "assessment of learner-level fit",
  "consistency_check": "check questions and answers against notes",
  "issues": [
    {
      "severity": "high|medium|low",
      "section": "planning|notes|flashcards|mcqs|short_questions|summary",
      "problem": "...",
      "recommended_fix": "..."
    }
  ],
  "strengths": ["..."],
  "review_summary": "..."
}
Check for unsupported facts, missing topics, confusing explanations, duplicate
questions, wrong answer keys, ambiguous MCQs, and level mismatch.
If there are no material problems, use overall_status "pass" and an empty issues list.
Be specific. Never claim external fact-checking or source verification.
"""
    result = groq_json_call(
        client, "Review stage", system,
        {
            "learner_profile": context["learner_profile"],
            "learning_plan": context["learning_plan"],
            "study_context": context["study_context"],
            "assessment": context["assessment"],
        },
        max_tokens=3500
    )
    require_keys(result, ["overall_status", "quality_score", "issues", "review_summary"], "Review stage")
    return result


def refinement_stage(client: Groq, context: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 5: apply review feedback and produce the final pack."""
    system = """
You are the Refinement Agent and final educational editor.
Use the learner profile, plan, notes, assessments, and review report.
Apply the review recommendations. Preserve correct content and improve only
where needed. Return the complete final study pack as JSON:
{
  "title": "...",
  "learning_objectives": ["..."],
  "study_plan": {
    "plan_title": "...",
    "modules": [
      {"module_number": 1, "module_title": "...", "topics": ["..."], "estimated_hours": 2}
    ],
    "recommended_study_method": ["..."],
    "milestones": ["..."]
  },
  "study_notes_markdown": "...",
  "module_explanations": [
    {"module_title": "...", "core_concepts": ["..."], "explanation": "...",
     "worked_example": "...", "common_mistakes": ["..."]}
  ],
  "key_terms": [{"term": "...", "definition": "..."}],
  "key_takeaways": ["..."],
  "flashcards": [{"front": "...", "back": "..."}],
  "mcqs": [
    {"question": "...", "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
     "answer": "A", "explanation": "..."}
  ],
  "short_questions": [{"question": "...", "model_answer": "..."}],
  "quick_revision_summary": "...",
  "revision_tips": ["..."],
  "refinement_notes": ["What was improved"]
}
Ensure MCQ answer keys are correct and options are distinct. Make the final content
internally consistent and aligned with the learner's level and requested counts.
Do not add fake citations or claim independent fact-checking.
"""
    result = groq_json_call(
        client, "Refinement stage", system,
        {
            "learner_profile": context["learner_profile"],
            "learning_plan": context["learning_plan"],
            "study_context": context["study_context"],
            "assessment": context["assessment"],
            "review_report": context["review_report"],
        },
        max_tokens=7500
    )
    require_keys(
        result,
        ["title", "study_notes_markdown", "flashcards", "mcqs",
         "short_questions", "quick_revision_summary"],
        "Refinement stage"
    )
    return result


# ============================================================
# 3. WORKFLOW ORCHESTRATOR — EXPLICIT CONTEXT PASSING
# ============================================================

def run_study_workflow(learner_profile: Dict[str, Any], api_key: str,
                       progress_callback=None) -> Dict[str, Any]:
    """
    Execute the five stages sequentially.
    Each stage reads previous outputs from the same context dictionary.
    On failure, the exception includes the failed stage and the caller retains
    the last saved context snapshot for diagnosis.
    """
    client = Groq(api_key=api_key, timeout=100.0, max_retries=1)
    context = {
        "learner_profile": learner_profile,
        "stage_status": {},
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }

    stages = [
        ("Planning", planning_stage, "learning_plan"),
        ("Context generation", context_generation_stage, "study_context"),
        ("Assessment", assessment_stage, "assessment"),
        ("Review", review_stage, "review_report"),
        ("Refinement", refinement_stage, "final_pack"),
    ]

    for stage_name, stage_function, output_key in stages:
        stage_status(context, stage_name, "running", "In progress")
        if progress_callback:
            progress_callback(stage_name, "running", context.copy())

        try:
            # Every stage receives the same context, including all previous outputs.
            output = stage_function(client, context)
            context[output_key] = output
            stage_status(context, stage_name, "completed", "Completed successfully")
            if progress_callback:
                progress_callback(stage_name, "completed", context.copy())
        except Exception as exc:
            stage_status(context, stage_name, "failed", str(exc))
            context["failed_stage"] = stage_name
            context["error"] = str(exc)
            if progress_callback:
                progress_callback(stage_name, "failed", context.copy())
            raise RuntimeError(f"{stage_name} failed: {exc}") from exc

    context["completed_at"] = datetime.now().isoformat(timespec="seconds")
    return context


