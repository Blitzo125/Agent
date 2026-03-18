"""Skill: personalized roadmap prompt template."""

from config import TOPIC_NAMES
from memory import _load_memory, _compute_level, _get_recent_session_summary
from tools.get_notes import get_notes

name = "roadmap"

ALL_TOPICS = list(TOPIC_NAMES.values())


def build_prompt(**kwargs) -> str:
    """Build a roadmap prompt using the user's full progress state."""
    mem    = _load_memory()
    p      = mem.get("progress", {})
    done   = p.get("lessons_done", [])
    scores = p.get("quiz_scores", {})
    xp     = p.get("total_xp", 0)
    level  = _compute_level(len(done))

    notes      = get_notes("overview")
    recent     = _get_recent_session_summary()
    remaining  = [t for t in ALL_TOPICS if t not in done]
    weak_areas = [t for t, s in scores.items() if s < 2]

    return f"""
ROADMAP TASK — create a personalized learning plan.

User profile:
  Level: {level}
  XP: {xp}
  Lessons completed ({len(done)}/10): {', '.join(done) or 'none'}
  Remaining topics: {', '.join(remaining) or 'all complete!'}
  Weak areas (quiz score < 2): {', '.join(weak_areas) or 'none'}
  Quiz scores: {scores or 'no quizzes taken yet'}

Recent session history:
{recent}

User's notes and knowledge:
{notes}

Produce a roadmap with this structure:

CURRENT STATUS
Brief assessment — where they stand, what's going well, what needs attention.

RECOMMENDED NEXT STEPS (numbered, in priority order)
For each step:
  - Topic name
  - Why this should come next (prerequisites, builds on what they know, fills a gap)
  - What to focus on specifically
  - Estimated effort (e.g. "~30 min lesson + quiz")

WEAK AREAS TO REVISIT
If any quiz scores are low, suggest specific review strategies.

STRETCH GOALS
Once the core curriculum is done, suggest 2-3 advanced topics or projects
that build on what they've learned.

Be specific and actionable. Reference their actual notes and scores.
"""
