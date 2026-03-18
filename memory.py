"""JSON-based persistence for notes, progress, and session logs.

Uses an in-process cache so repeated calls to _load_memory() within the
same request don't re-read the file from disk. _save_memory() writes
through and updates the cache.
"""

import json
import os
import tempfile
from datetime import date
from config import MEMORY_FILE

_cache: dict | None = None


def _load_memory() -> dict:
    global _cache
    if _cache is not None:
        return _cache

    try:
        with open(MEMORY_FILE) as f:
            mem = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        mem = {}

    mem.setdefault("topics_covered", [])
    mem.setdefault("notes", {})
    mem.setdefault("progress", {})
    mem["progress"].setdefault("lessons_done", [])
    mem["progress"].setdefault("quiz_scores", {})
    mem["progress"].setdefault("total_xp", 0)
    mem.setdefault("session_log", [])

    _cache = mem
    return mem


def _save_memory(mem: dict):
    """Atomic write — updates cache and persists to disk."""
    global _cache
    _cache = mem
    dir_ = os.path.dirname(MEMORY_FILE) or "."
    with tempfile.NamedTemporaryFile("w", dir=dir_, delete=False, suffix=".tmp") as f:
        json.dump(mem, f, indent=2)
        tmp = f.name
    os.replace(tmp, MEMORY_FILE)


def invalidate_cache():
    """Force next _load_memory() to re-read from disk."""
    global _cache
    _cache = None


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
