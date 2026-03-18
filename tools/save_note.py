from memory import _load_memory, _save_memory


def save_note(topic: str, content: str) -> str:
    """Save a key concept or insight to long-term memory.

    Args:
        topic:   Short label (e.g. "transformers_key_points").
        content: Content to save.

    Returns:
        Confirmation message.
    """
    try:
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


tool = save_note
