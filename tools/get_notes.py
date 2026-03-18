from memory import _load_memory, _compute_level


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


tool = get_notes
