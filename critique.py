"""Critique and reflection module.

Provides two evaluation strategies as standalone functions:
  - reflect: text-only self-evaluation (no tools)
  - critique: independent fact-checking via google_search + structured verdict

Both return (is_approved: bool, feedback: str).
The autonomous router decides when to call these and what to do with the results.
"""

import json
from google.genai import types
from config import MODEL_NAME, VERBOSE
from loop import agentic_loop, BUILTIN_TOOLS


def _build_critic_config():
    return types.GenerateContentConfig(
        system_instruction=(
            "You are an independent fact-checking critic. "
            "You are reviewing someone else's work — you did NOT write it. "
            "Your only job is to verify factual accuracy using google_search. "
            "You have no loyalty to the response you are reviewing. "
            "Be adversarial. Assume errors exist until search results prove otherwise."
        ),
        tools=BUILTIN_TOOLS,
        temperature=0.2,
    )


def _build_verdict_config():
    schema = {
        "type": "OBJECT",
        "properties": {
            "verdict":     {"type": "STRING", "enum": ["APPROVED", "NEEDS_WORK"]},
            "reasoning":   {"type": "STRING"},
            "corrections": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["verdict", "reasoning", "corrections"],
    }
    return types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema,
        temperature=0.0,
    )


CRITIC_CONFIG  = _build_critic_config()
VERDICT_CONFIG = _build_verdict_config()


def reflect(agent, user_input: str) -> tuple[bool, str]:
    """Text-only self-evaluation — no tools, pure reasoning.

    Returns (True, text) if the answer is complete, (False, text) if not.
    """
    reflection_text = agent._send_text_only(
        f"ORIGINAL REQUEST: {user_input}\n\n"
        "REFLECTION INSTRUCTIONS: You are a strict, skeptical reviewer. "
        "Your job is to find gaps — assume the response is incomplete until proven otherwise.\n\n"
        "Check each of these criteria against the previous response:\n"
        "1. Does it fully answer every part of the request?\n"
        "2. Are there missing details, shallow explanations, or skipped steps?\n"
        "3. If code was expected, is it present, correct, and does it show expected output?\n"
        "4. Is the depth appropriate — would a learner actually understand this?\n"
        "5. Is anything factually questionable or unverified?\n\n"
        "Only write COMPLETE if ALL five criteria pass with no reservations. "
        "Otherwise write INCOMPLETE and list every specific gap found.\n"
        "Output only this evaluation — do not repeat or re-answer the original request."
    ).strip()

    upper = reflection_text.upper().strip()
    first_line = upper.split("\n")[0]
    is_complete = (
        upper.startswith("COMPLETE") or
        ("COMPLETE" in first_line and "INCOMPLETE" not in first_line)
    )
    return is_complete, reflection_text


def critique(agent, original_request: str, previous_response: str) -> tuple[bool, str]:
    """Independent fact-checking via google_search + structured verdict extraction.

    Uses a fresh throwaway history so agent.history is never touched.
    Returns (True, feedback) if approved, (False, feedback) if needs work.
    """
    if not previous_response:
        return True, "APPROVED — nothing to critique."

    prompt = (
        f"ORIGINAL REQUEST:\n{original_request}\n\n"
        f"RESPONSE TO REVIEW:\n{previous_response}\n\n"
        "CRITIQUE INSTRUCTIONS:\n"
        "1. Identify 2-4 specific factual claims in the response above.\n"
        "2. For each claim, use google_search to verify against current sources.\n"
        "3. After searching, write your full assessment: which claims are correct, "
        "which are wrong or unverifiable, and cite specific sources.\n"
        "Be thorough and adversarial — assume errors exist until proven otherwise."
    )

    critique_history = [
        types.Content(role="user", parts=[types.Part(text=prompt)])
    ]

    if VERBOSE:
        print("  [Critique: verifying claims with search...]")

    critique_text = agentic_loop(
        agent.client, critique_history, CRITIC_CONFIG, verbose=VERBOSE
    ).strip()

    extraction_prompt = (
        "Below is a fact-check critique of a teaching response. "
        "Extract the verdict as JSON.\n\n"
        f"CRITIQUE:\n{critique_text}\n\n"
        "Return verdict='APPROVED' if all claims checked out, "
        "'NEEDS_WORK' if any claim was wrong or unverifiable. "
        "List specific corrections needed (empty array if APPROVED)."
    )

    try:
        extraction_response = agent.client.models.generate_content(
            model=MODEL_NAME,
            contents=[types.Content(role="user", parts=[types.Part(text=extraction_prompt)])],
            config=VERDICT_CONFIG,
        )
        verdict_obj  = json.loads(extraction_response.text)
        is_approved  = verdict_obj.get("verdict") == "APPROVED"
        reasoning    = verdict_obj.get("reasoning", "")
        corrections  = verdict_obj.get("corrections", [])

        if is_approved:
            feedback = f"APPROVED — {reasoning}"
        else:
            corr_str = "\n".join(f"- {c}" for c in corrections) if corrections else reasoning
            feedback = f"NEEDS_WORK — {reasoning}\n\nCorrections needed:\n{corr_str}"

    except Exception:
        upper       = critique_text.upper().strip()
        first_line  = upper.split("\n")[0]
        is_approved = (
            upper.startswith("APPROVED") or
            ("APPROVED" in first_line and "NEEDS_WORK" not in first_line)
        )
        feedback = critique_text

    return is_approved, feedback
