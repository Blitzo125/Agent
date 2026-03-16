from google import genai
from google.genai import types
from datetime import date
from config import (
    API_KEY, SYSTEM_PROMPT, VERBOSE, REFLECTION_ENABLED,
    MAX_REFLECTION_ATTEMPTS, MAX_HISTORY, MODEL_NAME,
)
from memory import get_notes, _load_memory, _compute_level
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
            "REFLECTION INSTRUCTIONS: Critically evaluate your previous response. "
            "Be honest and critical — not generous.\n"
            "- If the response fully addresses the request: write COMPLETE on the first line, then briefly say why.\n"
            "- If anything is missing or wrong: write INCOMPLETE on the first line, then list exactly "
            "what is missing or needs improvement.\n"
            "Output only this evaluation — do not repeat or re-answer the original request."
        ).strip()
        is_complete = reflection_text.upper().startswith("COMPLETE")
        return is_complete, reflection_text

    def _improve(self, reflection: str) -> str:
        """Phase 4 — produce an improved answer. Strips the INCOMPLETE prefix."""
        lines = reflection.strip().split("\n", 1)
        gaps  = lines[1].strip() if len(lines) > 1 else reflection
        return self.send(
            f"Your previous answer was incomplete. Here is what needs to be fixed:\n"
            f"{gaps}\n\n"
            "Provide a complete improved answer that addresses everything in the "
            "original request. Use google_search if needed.",
            config=self.builtin_config,
        )

    def _write_lesson_memory(self, topic: str, today: str):
        """Post-lesson memory pass — save notes and record progress.

        Runs as a separate custom_config call after teaching, because
        built-in tools and custom function calling cannot be combined.
        """
        self.send(
            f"You just delivered a lesson on '{topic}'. Now call both tools:\n"
            f"1. save_note('{topic}_lesson_{today}', '<3-5 bullet points of the key concepts you taught>') \n"
            f"2. record_progress('{topic}', 'lesson_done', 0)\n"
            "Call both tools now.",
            config=self.custom_config,
            verbose=VERBOSE,
        )

    def run(self, user_input: str) -> str:
        """
        Level 3 agentic loop: Plan → Execute → Reflect → Improve (if needed).
        Used for all free-form questions and meta-commands (papers, roadmap).

        Memory context is fetched directly in Python and injected into the
        planning prompt, so no tool call is needed for get_notes.
        """
        # Pre-fetch memory context in Python — avoids needing get_notes as a
        # tool call, which would conflict with the built-in tools in execute.
        notes    = get_notes("overview")
        enriched = f"User context from memory:\n{notes}\n\nRequest: {user_input}"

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
            for attempt in range(MAX_REFLECTION_ATTEMPTS):
                if VERBOSE:
                    print(f"\n  [Phase 3: Reflecting (attempt {attempt + 1}/{MAX_REFLECTION_ATTEMPTS})...]")
                is_complete, reflection = self._reflect(user_input)

                if is_complete:
                    if VERBOSE:
                        print("  [Reflection: complete]\n")
                    break

                if VERBOSE:
                    print("  [Reflection: incomplete — improving]\n")
                improved = self._improve(reflection)
                if improved:
                    answer = improved

        return answer

    # ── Lesson ────────────────────────────────────────────────────────────────

    def teach(self, topic: str) -> str:
        """
        Deliver a structured lesson.

        Memory context is injected into the task prompt directly (no get_notes
        tool call needed). After execution, a separate custom_config pass saves
        the lesson notes and records progress.
        """
        mem    = _load_memory()
        p      = mem.get("progress", {})
        done   = p.get("lessons_done", [])
        scores = p.get("quiz_scores", {})
        level  = _compute_level(len(done))
        today  = date.today().isoformat()

        # Fetch notes directly — no tool call needed here
        notes        = get_notes("overview")
        already_done = "Already completed" if topic in done else "Not yet covered"
        score_note   = f"Last quiz score: {scores.get(topic, 'not taken')}/3" if topic in scores else ""

        task = f"""
TEACHING TASK — execute these steps in order for topic: "{topic}"

User profile:
  Level: {level}
  Lessons completed: {', '.join(done) or 'none'}
  This topic: {already_done}. {score_note}
  Date: {today}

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

        # Post-execution: save notes and record progress via custom tools pass
        if VERBOSE:
            print("\n  [Saving lesson to memory...]")
        self._write_lesson_memory(topic, today)

        # Phase 3 & 4: Reflect and improve if needed
        if REFLECTION_ENABLED:
            for attempt in range(MAX_REFLECTION_ATTEMPTS):
                if VERBOSE:
                    print(f"\n  [Phase 3: Reflecting on lesson (attempt {attempt + 1}/{MAX_REFLECTION_ATTEMPTS})...]")
                is_complete, reflection = self._reflect(
                    f"Deliver a complete structured lesson on: {topic} — "
                    "including hook, concept, how it works, a code example, and a real-world application."
                )

                if is_complete:
                    if VERBOSE:
                        print("  [Reflection: lesson complete]\n")
                    break

                if VERBOSE:
                    print("  [Reflection: lesson incomplete — improving]\n")
                improved = self._improve(reflection)
                if improved:
                    answer = improved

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
