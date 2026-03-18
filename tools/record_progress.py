from memory import _load_memory, _save_memory, _log_session_event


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

        if phase == "quiz_done":
            _log_session_event("quiz_taken", {"topic": topic, "score": score})

        return result
    except Exception as e:
        return f"Could not record progress: {e}"


tool = record_progress
