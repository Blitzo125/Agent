"""Tool: list available topics with completion status."""

from config import TOPIC_NAMES
from memory import _load_memory


def list_topics() -> str:
    """Return the curriculum with completion status and quiz scores.

    Returns:
        Formatted list of all topics with done/not-done status.
    """
    mem    = _load_memory()
    p      = mem.get("progress", {})
    done   = p.get("lessons_done", [])
    scores = p.get("quiz_scores", {})

    lines = []
    for num, name in sorted(TOPIC_NAMES.items(), key=lambda x: int(x[0])):
        status = "done" if name in done else "not done"
        score  = scores.get(name)
        score_str = f" | quiz: {score}/3" if score is not None else ""
        lines.append(f"  {num}. {name} [{status}{score_str}]")

    total = len(done)
    xp    = p.get("total_xp", 0)
    lines.append(f"\n  Progress: {total}/10 lessons | XP: {xp}")
    return "\n".join(lines)


tool = list_topics
