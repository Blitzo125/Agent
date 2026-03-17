import json
from google import genai
from google.genai import types
from datetime import date
from config import (
    API_KEY, SYSTEM_PROMPT, VERBOSE, REFLECTION_ENABLED,
    MAX_REFLECTION_ATTEMPTS, MAX_HISTORY, MODEL_NAME, CRITIQUE_MODE,
)
from memory import (
    get_notes, save_note, record_progress,
    _load_memory, _compute_level,
    _log_session_event, _get_recent_session_summary,
)
from loop import agentic_loop, BUILTIN_TOOLS, CUSTOM_TOOLS

# ─── Teaching agent ───────────────────────────────────────────────────────────

class TeachingAgent:
    def __init__(self):
        self.client = genai.Client(api_key=API_KEY)

        # Built-in tools only (google_search, url_context).
        # Used for research, teaching, and improvement phases.
        self.builtin_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=BUILTIN_TOOLS,
            temperature=0.7,
        )

        # Custom tools only (save_note, get_notes, record_progress).
        # Used for memory operations and quiz interactions.
        # Cannot be combined with built-in tools in the same request.
        self.custom_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=CUSTOM_TOOLS,
            temperature=0.7,
        )

        # No tools — pure reasoning for planning and reflection phases.
        self.text_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.7,
        )

        # Critic agent — independent fact-checker with search, low temperature.
        self.critic_config = types.GenerateContentConfig(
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

        # Structured verdict extraction — no tools, enforced JSON output.
        # Used as a second pass after the free-form critic search pass.
        self._verdict_schema = {
            "type": "OBJECT",
            "properties": {
                "verdict":     {"type": "STRING", "enum": ["APPROVED", "NEEDS_WORK"]},
                "reasoning":   {"type": "STRING"},
                "corrections": {"type": "ARRAY", "items": {"type": "STRING"}},
            },
            "required": ["verdict", "reasoning", "corrections"],
        }
        self.verdict_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=self._verdict_schema,
            temperature=0.0,
        )

        self.last_topic = ""
        self.in_quiz    = False
        self.reset()

    # ── Core send methods ─────────────────────────────────────────────────────

    def send(self, message: str, config: types.GenerateContentConfig = None, verbose: bool = True) -> str:
        """Send a message through the agentic loop with the given config."""
        if config is None:
            config = self.builtin_config
        self._trim_history()
        self.history.append(
            types.Content(role="user", parts=[types.Part(text=message)])
        )
        return agentic_loop(self.client, self.history, config, verbose)

    def _send_text_only(self, message: str) -> str:
        """Send a message expecting only a text response (no tool calls).

        Used for planning and reflection — phases where the model should reason,
        not act. Appends to the same history so context is preserved.
        """
        self._trim_history()
        self.history.append(
            types.Content(role="user", parts=[types.Part(text=message)])
        )
        response = self.client.models.generate_content(
            model=MODEL_NAME,
            contents=self.history,
            config=self.text_config,
        )
        if not response.candidates:
            return ""
        model_turn = response.candidates[0].content
        self.history.append(model_turn)
        return response.text or ""

    # ── Level 3 phases ────────────────────────────────────────────────────────

    def _create_plan(self, user_input: str) -> str:
        """Phase 1 — write a numbered plan before acting. Text-only, no tools."""
        return self._send_text_only(
            f"TASK: {user_input}\n\n"
            "PLANNING INSTRUCTIONS: Write a clear numbered step-by-step plan to complete "
            "this task. For each step, state exactly what you will do and which tool "
            "(if any) you will use. Be specific. Output the plan only — do not execute it yet."
        )

    def _execute(self) -> str:
        """Phase 2 — execute the plan using built-in tools (google_search, url_context)."""
        return self.send(
            "Now execute your plan step by step. "
            "Use google_search and url_context as needed for each step. "
            "When all steps are complete, provide your final answer.",
            config=self.builtin_config,
        )

    def _reflect(self, user_input: str) -> tuple[bool, str]:
        """Phase 3 — evaluate whether the previous response fully addressed the request.

        Text-only: reflection is pure reasoning, no tools needed.
        Does NOT duplicate the answer — it is already in history.

        Returns:
            (True, reflection_text)  if the answer is complete
            (False, reflection_text) if the answer needs improvement
        """
        reflection_text = self._send_text_only(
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

        # Robust multi-check: handle any prefix text the model might add
        upper = reflection_text.upper().strip()
        first_line = upper.split("\n")[0]
        is_complete = (
            upper.startswith("COMPLETE") or
            ("COMPLETE" in first_line and "INCOMPLETE" not in first_line)
        )
        return is_complete, reflection_text

    def _critique(self, original_request: str, previous_response: str) -> tuple[bool, str]:
        """Phase 3 (critic mode) — verify factual claims using google_search.

        Two-step approach:
          1. Free-form critic pass with google_search (built-in tools + open text).
          2. Structured extraction pass — no tools, response_schema enforces JSON verdict.
        This is necessary because Gemini cannot combine response_schema with built-in tools
        in a single request.

        Uses a fresh throwaway history so self.history is never touched.
        Returns (True, feedback) if approved, (False, feedback) if needs work —
        same signature as _reflect() so _improve() is untouched.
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
            self.client, critique_history, self.critic_config, verbose=VERBOSE
        ).strip()

        # Step 2: Structured extraction — parse the free-form critique into a verdict object
        extraction_prompt = (
            "Below is a fact-check critique of a teaching response. "
            "Extract the verdict as JSON.\n\n"
            f"CRITIQUE:\n{critique_text}\n\n"
            "Return verdict='APPROVED' if all claims checked out, "
            "'NEEDS_WORK' if any claim was wrong or unverifiable. "
            "List specific corrections needed (empty array if APPROVED)."
        )

        try:
            extraction_response = self.client.models.generate_content(
                model=MODEL_NAME,
                contents=[types.Content(role="user", parts=[types.Part(text=extraction_prompt)])],
                config=self.verdict_config,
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
            # Fallback: use raw critique text with string-based verdict detection
            upper       = critique_text.upper().strip()
            first_line  = upper.split("\n")[0]
            is_approved = (
                upper.startswith("APPROVED") or
                ("APPROVED" in first_line and "NEEDS_WORK" not in first_line)
            )
            feedback = critique_text

        return is_approved, feedback

    def _improve(self, reflection: str) -> str:
        """Phase 4 — produce an improved answer.

        Strips the INCOMPLETE / NEEDS_WORK first-line prefix before sending,
        so the model sees only the actionable gaps/corrections.
        """
        lines = reflection.strip().split("\n", 1)
        gaps  = lines[1].strip() if len(lines) > 1 else reflection
        return self.send(
            f"Your previous answer has issues that must be fixed:\n"
            f"{gaps}\n\n"
            "Provide a complete, corrected answer that fully addresses the original "
            "request and resolves every issue listed above. Use google_search if needed.",
            config=self.builtin_config,
        )

    def _write_lesson_memory(self, topic: str, today: str):
        """Post-lesson memory pass — save notes and record progress directly.

        Synthesizes a summary from the model via text-only call, then calls
        save_note() and record_progress() as Python functions directly.
        This guarantees memory is saved — no risk of the model skipping tool calls.
        """
        summary = self._send_text_only(
            f"Summarize the lesson you just delivered on '{topic}' "
            "as exactly 3-5 bullet points covering the key concepts. "
            "Bullet points only — no intro, no outro."
        )
        save_note(
            f"{topic}_lesson_{today}",
            summary or f"Lesson on {topic} delivered {today}.",
        )
        record_progress(topic, "lesson_done", 0)
        _log_session_event("lesson_completed", {"topic": topic, "date": today})

    def run(self, user_input: str) -> str:
        """
        Level 3 agentic loop: Plan → Execute → Reflect → Improve (if needed).
        Used for all free-form questions and meta-commands (papers, roadmap).

        Memory context (notes + recent episodic log) is fetched in Python and
        injected into the planning prompt — no tool call needed for get_notes.
        """
        notes   = get_notes("overview")
        recent  = _get_recent_session_summary()
        enriched = (
            f"Recent session history:\n{recent}\n\n"
            f"User notes:\n{notes}\n\n"
            f"Request: {user_input}"
        )

        if VERBOSE:
            print("\n  [Phase 1: Planning...]")
        plan = self._create_plan(enriched)
        if plan and VERBOSE:
            preview = plan[:300].replace("\n", "\n  ")
            print(f"\n  Plan:\n  {preview}{'...' if len(plan) > 300 else ''}\n")

        if VERBOSE:
            print("  [Phase 2: Executing...]")
        answer = self._execute()

        if not answer:
            return "I was unable to complete this task. Please try rephrasing your request."

        if REFLECTION_ENABLED:
            phase_label = "Critiquing" if CRITIQUE_MODE else "Reflecting"
            for attempt in range(MAX_REFLECTION_ATTEMPTS):
                if VERBOSE:
                    print(f"\n  [Phase 3: {phase_label} (attempt {attempt + 1}/{MAX_REFLECTION_ATTEMPTS})...]")
                if CRITIQUE_MODE:
                    is_approved, feedback = self._critique(user_input, answer)
                else:
                    is_approved, feedback = self._reflect(user_input)

                if is_approved:
                    if VERBOSE:
                        print(f"  [{phase_label}: approved]\n")
                    break

                if VERBOSE:
                    print(f"  [{phase_label}: needs work — improving]\n")
                improved = self._improve(feedback)
                if improved:
                    answer = improved
                    _log_session_event("improvement_made", {
                        "request": user_input[:80],
                        "attempt": attempt + 1,
                    })

        return answer

    # ── Lesson ────────────────────────────────────────────────────────────────

    def teach(self, topic: str) -> str:
        """
        Deliver a structured lesson.

        Memory context (notes + recent episodic log) is injected into the task
        prompt directly. After execution, _write_lesson_memory() saves notes and
        records progress via direct Python calls (not model tool calls).
        """
        mem    = _load_memory()
        p      = mem.get("progress", {})
        done   = p.get("lessons_done", [])
        scores = p.get("quiz_scores", {})
        level  = _compute_level(len(done))
        today  = date.today().isoformat()

        notes        = get_notes("overview")
        recent       = _get_recent_session_summary()
        already_done = "Already completed" if topic in done else "Not yet covered"
        score_note   = f"Last quiz score: {scores.get(topic, 'not taken')}/3" if topic in scores else ""

        task = f"""
TEACHING TASK — execute these steps in order for topic: "{topic}"

User profile:
  Level: {level}
  Lessons completed: {', '.join(done) or 'none'}
  This topic: {already_done}. {score_note}
  Date: {today}

Recent session history:
{recent}

User's existing knowledge (from memory):
{notes}

Steps:
1. Use google_search to find 1-2 current sources on "{topic} 2024 2025".
2. (Optional) If you find a key paper or doc URL, use url_context to read it.
3. Deliver a complete, structured lesson:
     - Hook — one surprising fact or analogy to make it memorable
     - Concept — what it is and why it exists
     - How it works — technical depth, internals, step by step
     - Code example — write clean, correct code with expected output shown
     - One real-world application
4. End your response with exactly this line:
   "Lesson complete  Type 'quiz' to test yourself, or ask me anything."
"""
        self.last_topic = topic
        self.in_quiz    = False

        # Phase 2: Execute with built-in tools (search, url)
        if VERBOSE:
            print("\n  [Phase 2: Executing lesson...]")
        answer = self.send(task, config=self.builtin_config)

        if not answer:
            return "I was unable to complete the lesson. Please try again."

        # Phase 3 & 4: Critique/reflect and improve if needed
        if REFLECTION_ENABLED:
            lesson_spec = (
                f"Deliver a complete structured lesson on: {topic} — "
                "including hook, concept, how it works, a code example, and a real-world application."
            )
            phase_label = "Critiquing" if CRITIQUE_MODE else "Reflecting"
            for attempt in range(MAX_REFLECTION_ATTEMPTS):
                if VERBOSE:
                    print(f"\n  [Phase 3: {phase_label} lesson (attempt {attempt + 1}/{MAX_REFLECTION_ATTEMPTS})...]")
                if CRITIQUE_MODE:
                    is_approved, feedback = self._critique(lesson_spec, answer)
                else:
                    is_approved, feedback = self._reflect(lesson_spec)

                if is_approved:
                    if VERBOSE:
                        print(f"  [{phase_label}: approved]\n")
                    break

                if VERBOSE:
                    print(f"  [{phase_label}: needs work — improving]\n")
                improved = self._improve(feedback)
                if improved:
                    answer = improved
                    _log_session_event("improvement_made", {
                        "topic":   topic,
                        "attempt": attempt + 1,
                    })

        # Post-lesson: save notes and record progress via direct Python calls.
        # Runs after critique+improve so memory captures the final, corrected lesson.
        if VERBOSE:
            print("\n  [Saving lesson to memory...]")
        self._write_lesson_memory(topic, today)

        return answer

    # ── Quiz ──────────────────────────────────────────────────────────────────

    def start_quiz(self, topic: str) -> str:
        """Begin a 3-question quiz. Uses custom_config so record_progress works."""
        self.in_quiz    = True
        self.last_topic = topic
        return self.send(
            f"Start a 3-question quiz on {topic}. "
            "Ask question 1 now. Wait for my answer before asking question 2. "
            "After all 3 answers: give a final score, then call "
            f"record_progress('{topic}', 'quiz_done', <score 0-3>).",
            config=self.custom_config,
        )

    # ── History management ────────────────────────────────────────────────────

    def _trim_history(self):
        """
        Keep history under MAX_HISTORY Content objects.
        Trims only at a clean user-text boundary to avoid splitting a
        tool-call/tool-result pair mid-flight.
        Falls back to a hard trim at the midpoint if no boundary is found.
        """
        if len(self.history) <= MAX_HISTORY:
            return

        keep_after = len(self.history) - MAX_HISTORY
        for i in range(keep_after, len(self.history)):
            c = self.history[i]
            if c.role == "user" and any(getattr(p, "text", None) for p in c.parts):
                self.history = self.history[i:]
                return

        # Fallback: no clean boundary found — hard-trim to the most recent half
        self.history = self.history[len(self.history) // 2:]

    def reset(self):
        """Clear conversation history. Saved notes and progress are kept."""
        self.history: list = []
        self.in_quiz       = False
