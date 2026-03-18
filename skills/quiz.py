"""Skill: quiz prompt template."""

from memory import _load_memory, _compute_level, _get_recent_session_summary
from tools.get_notes import get_notes

name = "quiz"

DIFFICULTY_BY_LEVEL = {
    "new learner": "easy — focus on definitions, basic concepts, and recognition",
    "beginner":    "moderate — include 'why' and 'how' questions, not just 'what'",
    "intermediate": "challenging — ask about trade-offs, edge cases, and comparisons",
    "advanced":    "hard — ask about internals, research context, and nuanced distinctions",
}


def build_prompt(topic: str) -> str:
    """Build a quiz prompt adapted to the user's level and history."""
    mem    = _load_memory()
    p      = mem.get("progress", {})
    done   = p.get("lessons_done", [])
    scores = p.get("quiz_scores", {})
    level  = _compute_level(len(done))

    difficulty = DIFFICULTY_BY_LEVEL.get(level, DIFFICULTY_BY_LEVEL["new learner"])
    prev_score = scores.get(topic)
    notes      = get_notes(topic)
    recent     = _get_recent_session_summary()

    retry_note = ""
    if prev_score is not None:
        if prev_score == 3:
            retry_note = (
                "The user got a perfect score last time. Make this quiz harder — "
                "ask deeper questions they haven't seen before."
            )
        elif prev_score >= 2:
            retry_note = "The user did well before. Keep similar difficulty but use fresh questions."
        else:
            retry_note = (
                "The user struggled last time. Focus on the fundamentals they likely "
                "missed. Use different wording and examples to test the same concepts."
            )

    return f"""
QUIZ TASK — topic: "{topic}"

User profile:
  Level: {level}
  Previous score on this topic: {prev_score if prev_score is not None else 'never taken'}
  Difficulty: {difficulty}
{retry_note}

Recent session context:
{recent}

What the user knows about this topic (from notes):
{notes}

Instructions:
1. Ask exactly 3 questions, one at a time. Wait for the user's answer before
   asking the next question.
2. Mix question types across the 3 questions:
   - Conceptual: "What is X and why does it matter?"
   - Applied: "Given this scenario, what would happen if...?"
   - Code/technical: "What does this code output?" or "Write a snippet that..."
3. After each answer, briefly say whether they're right or wrong, give a short
   explanation, and then ask the next question.
4. After all 3 answers, provide:
   - Final score (X/3)
   - One sentence on what they did well
   - One sentence on what to review
   - Then call record_progress('{topic}', 'quiz_done', <score 0-3>)
"""
