"""Skill: papers search prompt template."""

from memory import _load_memory, _compute_level, _get_recent_session_summary
from tools.get_notes import get_notes

name = "papers"

FRAMING_BY_LEVEL = {
    "new learner": (
        "The user is new to AI. Explain each paper in plain language — "
        "avoid jargon, focus on the 'so what' and real-world impact."
    ),
    "beginner": (
        "The user knows basics. Give clear summaries with some technical detail, "
        "but still translate the key contribution into practical terms."
    ),
    "intermediate": (
        "The user has solid foundations. Include technical contributions, "
        "methodology highlights, and how each paper connects to prior work."
    ),
    "advanced": (
        "The user is experienced. Go deep — discuss methodology, experimental "
        "design, limitations, and where each paper sits in the broader research landscape."
    ),
}


def build_prompt(topic: str) -> str:
    """Build a paper search prompt adapted to the user's level."""
    mem   = _load_memory()
    p     = mem.get("progress", {})
    done  = p.get("lessons_done", [])
    level = _compute_level(len(done))

    framing = FRAMING_BY_LEVEL.get(level, FRAMING_BY_LEVEL["new learner"])
    notes   = get_notes(topic)
    recent  = _get_recent_session_summary()

    return f"""
PAPER SEARCH TASK — topic: "{topic}"

User profile:
  Level: {level}
  Framing: {framing}

What the user already knows (from notes):
{notes}

Recent session context:
{recent}

Find the 3-5 most important recent papers on "{topic}" (prioritize 2024-2025,
from venues like NeurIPS, ICML, ICLR, ACL, arXiv).

For each paper, provide:
  - Title and authors (year)
  - The problem it addresses (1-2 sentences)
  - Key contribution / finding (1-2 sentences)
  - Why the user should care — how it connects to what they're learning

Read the abstract of at least one paper for deeper detail.
End with a "Start here" recommendation — which paper to read first and why.
"""
