"""Skill: lesson prompt template."""

from datetime import date
from memory import _load_memory, _compute_level, _get_recent_session_summary
from tools.get_notes import get_notes

name = "lesson"

DEPTH_BY_LEVEL = {
    "new learner": (
        "Use simple analogies and everyday language. "
        "Assume no prior ML/AI knowledge. "
        "Explain every technical term when you first use it."
    ),
    "beginner": (
        "The user knows basic AI concepts. "
        "You can use standard terminology but still explain new jargon. "
        "Include more technical detail than for a complete beginner."
    ),
    "intermediate": (
        "The user has solid fundamentals. "
        "Go deeper into math, architecture details, and implementation trade-offs. "
        "Compare approaches and discuss limitations, not just how things work."
    ),
    "advanced": (
        "The user is experienced. "
        "Focus on cutting-edge developments, open research problems, and subtle nuances. "
        "Discuss papers, benchmarks, and production considerations."
    ),
}


def build_prompt(topic: str) -> str:
    """Build a lesson task prompt adapted to the user's level and history."""
    mem    = _load_memory()
    p      = mem.get("progress", {})
    done   = p.get("lessons_done", [])
    scores = p.get("quiz_scores", {})
    level  = _compute_level(len(done))
    today  = date.today().isoformat()

    notes  = get_notes("overview")
    recent = _get_recent_session_summary()
    depth  = DEPTH_BY_LEVEL.get(level, DEPTH_BY_LEVEL["new learner"])

    is_repeat   = topic in done
    prev_score  = scores.get(topic)
    status_line = "Already completed" if is_repeat else "Not yet covered"
    score_line  = f"Last quiz score: {prev_score}/3" if prev_score is not None else ""

    repeat_instruction = ""
    if is_repeat and prev_score is not None and prev_score < 2:
        repeat_instruction = (
            "The user scored poorly last time. Identify likely weak areas from "
            "their notes and reinforce those concepts with different examples and "
            "a clearer explanation. Don't just repeat the same lesson."
        )
    elif is_repeat:
        repeat_instruction = (
            "The user has already completed this topic. Go one level deeper — "
            "cover advanced subtopics, recent developments, or implementation details "
            "that a first lesson would skip."
        )

    return f"""
TEACHING TASK — topic: "{topic}"

User profile:
  Level: {level}
  Lessons completed: {', '.join(done) or 'none'}
  This topic: {status_line}. {score_line}
  Date: {today}

Depth guidance: {depth}
{repeat_instruction}

Recent session history:
{recent}

User's existing knowledge (from memory):
{notes}

Deliver a complete, structured lesson:

HOOK
Start with one surprising fact, counterintuitive insight, or vivid analogy
that makes the topic immediately interesting.

WHAT & WHY
Define the concept clearly. Explain *why* it was invented — what problem
existed before, and how this solves it.

HOW IT WORKS
Walk through the internals step by step. Use diagrams in ASCII/text if
helpful. Cover the key algorithm, architecture, or mechanism.

CODE EXAMPLE
Write a clean, runnable code example that demonstrates the core idea.
Show the expected output. Keep it focused — one concept per example.

REAL-WORLD APPLICATION
Give one concrete, specific example of this concept being used in
production or research (company name, product, paper — be specific).

KEY TAKEAWAYS
End with 3-4 bullet-point takeaways the user should remember.

End with: "Lesson complete — Type 'quiz' to test yourself, or ask me anything."
"""
