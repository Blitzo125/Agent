import json
import os
import tempfile
from datetime import date
from config import MEMORY_FILE

# ─── Memory helpers ───────────────────────────────────────────────────────────

def _load_memory() -> dict:
    try:
        with open(MEMORY_FILE) as f:
            mem = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        mem = {}
    # Always fill defaults regardless of source — prevents KeyErrors on partial schemas
    mem.setdefault("topics_covered", [])
    mem.setdefault("notes", {})
    mem.setdefault("progress", {})
    mem["progress"].setdefault("lessons_done", [])
    mem["progress"].setdefault("quiz_scores", {})
    mem["progress"].setdefault("total_xp", 0)
    mem.setdefault("session_log", [])
    return mem


def _save_memory(mem: dict):
    """Atomic write — prevents corruption if process crashes mid-write."""
    dir_ = os.path.dirname(MEMORY_FILE) or "."
    with tempfile.NamedTemporaryFile("w", dir=dir_, delete=False, suffix=".tmp") as f:
        json.dump(mem, f, indent=2)
        tmp = f.name
    os.replace(tmp, MEMORY_FILE)  # atomic on POSIX


def _log_session_event(event_type: str, data: dict):
    """Append a timestamped event to the episodic session log (rolling 100)."""
    mem = _load_memory()
    log = mem.setdefault("session_log", [])
    log.append({
        "ts":   date.today().isoformat(),
        "type": event_type,
        "data": data,
    })
    mem["session_log"] = log[-100:]
    _save_memory(mem)


def _get_recent_session_summary() -> str:
    """Return the last 5 session events formatted as bullet points."""
    mem = _load_memory()
    log = mem.get("session_log", [])
    if not log:
        return "No previous sessions recorded."
    lines = []
    for event in log[-5:]:
        ts    = event.get("ts", "?")
        etype = event.get("type", "?")
        data  = event.get("data", {})
        lines.append(f"- [{ts}] {etype}: {data}")
    return "\n".join(lines)


def _compute_level(lessons_done: int) -> str:
    if lessons_done == 0:
        return "new learner"
    if lessons_done < 3:
        return "beginner"
    if lessons_done < 7:
        return "intermediate"
    return "advanced"


# ─── Custom tools ────────────────────────────────────────────────────────────

def save_note(topic: str, content: str) -> str:
    """Save a key concept or insight to long-term memory.

    Args:
        topic:   Short label (e.g. "transformers_key_points").
        content: Content to save.

    Returns:
        Confirmation message.
    """
    try:
        # Input validation — prevent unbounded growth
        topic   = topic[:200]
        content = content[:5000]

        mem = _load_memory()

        if len(mem["notes"]) >= 500 and topic not in mem["notes"]:
            return "Note limit reached."

        mem["notes"][topic] = content
        if topic not in mem["topics_covered"]:
            mem["topics_covered"].append(topic)
        _save_memory(mem)
        return f"Saved note: '{topic}'"
    except Exception as e:
        return f"Could not save: {e}"


def get_notes(query: str = "") -> str:
    """Retrieve saved notes and learning history.

    Args:
        query: Topic to search for. Empty string returns full overview.

    Returns:
        Relevant notes or a summary of all saved content.
    """
    try:
        mem = _load_memory()
        p   = mem.get("progress", {})

        if not query or query in ("", "overview", "session start", "all"):
            done   = p.get("lessons_done", [])
            scores = p.get("quiz_scores", {})
            level  = _compute_level(len(done))
            notes  = "\n\n".join(f"[{k}]\n{v}" for k, v in list(mem["notes"].items())[-8:])
            return (
                f"User level: {level}\n"
                f"Lessons done: {', '.join(done) or 'none'}\n"
                f"Quiz scores: {scores or 'none'}\n\n"
                f"Recent notes:\n{notes or 'none'}"
            )

        q    = query.lower()
        hits = [f"[{k}]\n{v}" for k, v in mem["notes"].items() if q in k.lower() or q in v.lower()]
        return "\n\n".join(hits[:4]) if hits else f"No notes for '{query}'."
    except Exception as e:
        return f"Could not read notes: {e}"


def record_progress(topic: str, phase: str, score: int = 0) -> str:
    """Record a learning milestone. ALWAYS call this at lesson end and quiz end.

    Args:
        topic: Topic name (e.g. "Transformers & Attention").
        phase: "lesson_done" or "quiz_done".
        score: Quiz score 0-3 (only for quiz_done).

    Returns:
        Updated progress summary.
    """
    try:
        mem = _load_memory()
        p = mem.setdefault("progress", {})
        p.setdefault("lessons_done", [])
        p.setdefault("quiz_scores", {})
        p.setdefault("total_xp", 0)

        if phase == "lesson_done":
            if topic not in p["lessons_done"]:
                p["lessons_done"].append(topic)
                p["total_xp"] = p.get("total_xp", 0) + 10
        elif phase == "quiz_done":
            # Delta-based XP — only reward improvement, never double-count
            old_score = p["quiz_scores"].get(topic, 0)
            p["quiz_scores"][topic] = score
            p["total_xp"] = p.get("total_xp", 0) + max(0, score - old_score) * 5
            if topic not in p["lessons_done"]:
                p["lessons_done"].append(topic)

        if topic not in mem["topics_covered"]:
            mem["topics_covered"].append(topic)

        _save_memory(mem)
        done = len(p["lessons_done"])
        xp   = p.get("total_xp", 0)
        result = f"Progress saved — {topic} {phase}. Total lessons: {done}/10. XP: {xp}."

        # Episodic log for quizzes
        if phase == "quiz_done":
            _log_session_event("quiz_taken", {"topic": topic, "score": score})

        return result
    except Exception as e:
        return f"Could not record progress: {e}"
