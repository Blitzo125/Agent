"""TeachingAgent — autonomous router-based agent.

The model decides what action to take at each step via structured JSON output.
No hardcoded phase sequence: the model plans, searches, reflects, and responds
on its own terms.
"""

import json
from google import genai
from google.genai import types
from config import (
    API_KEY, SYSTEM_PROMPT, VERBOSE, MODEL_NAME,
    MAX_HISTORY, MAX_AUTONOMOUS_STEPS,
    ROUTER_SCHEMA, ROUTER_PROMPT,
)
from memory import (
    _load_memory, _compute_level,
    _get_recent_session_summary, _log_session_event,
    invalidate_cache,
)
from tools.get_notes import get_notes
from tools.save_note import save_note
from tools.record_progress import record_progress
from tools.run_python import run_python
from tools.list_topics import list_topics
from tools import CUSTOM_TOOLS
from loop import agentic_loop, BUILTIN_TOOLS
from skills import SKILLS

_TRACE_WINDOW = 8
_TRACE_PREVIEW_LEN = 300


class TeachingAgent:
    def __init__(self):
        self.client = genai.Client(api_key=API_KEY)

        self.builtin_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=BUILTIN_TOOLS,
            temperature=0.7,
        )

        self.custom_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=CUSTOM_TOOLS,
            temperature=0.7,
        )

        self.text_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.7,
        )

        self.router_config = types.GenerateContentConfig(
            system_instruction=ROUTER_PROMPT,
            response_mime_type="application/json",
            response_schema=ROUTER_SCHEMA,
            temperature=0.0,
        )

        self.last_topic = ""
        self.in_quiz    = False
        self._lesson_skill = SKILLS.get("lesson")
        self._quiz_skill   = SKILLS.get("quiz")
        self.reset()

    # ── Utility methods ───────────────────────────────────────────────────────

    def send(self, message: str, config=None, verbose: bool = True) -> str:
        """Send a message through the agentic loop with the given config."""
        if config is None:
            config = self.builtin_config
        self._trim_history()
        self.history.append(
            types.Content(role="user", parts=[types.Part(text=message)])
        )
        return agentic_loop(self.client, self.history, config, verbose)

    def _send_text_only(self, message: str) -> str:
        """Send a message expecting only a text response (no tool calls)."""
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

    # ── Router ────────────────────────────────────────────────────────────────

    def _route(self, trace: list[dict]) -> dict:
        """Call the router model with the execution trace, return JSON decision."""
        trace_text = self._format_trace(trace)
        contents = [
            types.Content(role="user", parts=[types.Part(text=trace_text)])
        ]

        response = self.client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=self.router_config,
        )

        if not response.candidates:
            return {"reasoning": "No response", "action": "respond", "message": "I couldn't process that. Please try again."}

        try:
            return json.loads(response.text)
        except (json.JSONDecodeError, TypeError):
            return {"reasoning": "Parse error", "action": "respond", "message": response.text or ""}

    def _format_trace(self, trace: list[dict]) -> str:
        """Format the most recent trace entries for the router's context."""
        if not trace:
            return "No actions taken yet."

        window = trace[-_TRACE_WINDOW:] if len(trace) > _TRACE_WINDOW else trace
        skipped = len(trace) - len(window)

        lines = []
        if skipped:
            lines.append(f"[{skipped} earlier steps omitted]")
        for i, entry in enumerate(window, skipped + 1):
            action = entry.get("action", "?")
            result = entry.get("result", "")
            if len(result) > _TRACE_PREVIEW_LEN:
                result = result[:_TRACE_PREVIEW_LEN] + "..."
            lines.append(f"Step {i} [{action}]: {result}")

        return "\n\n".join(lines)

    # ── Action executors ──────────────────────────────────────────────────────

    def _search(self, query: str) -> str:
        """Execute a web search via google_search in a throwaway context."""
        search_history = [
            types.Content(role="user", parts=[types.Part(
                text=f"Search for: {query}\n\nReturn a concise summary of the most relevant results with sources."
            )])
        ]
        return agentic_loop(self.client, search_history, self.builtin_config, verbose=VERBOSE)

    def _read_url(self, url: str) -> str:
        """Read a URL via url_context in a throwaway context."""
        url_history = [
            types.Content(role="user", parts=[types.Part(
                text=f"Read and summarize the content at: {url}"
            )])
        ]
        return agentic_loop(self.client, url_history, self.builtin_config, verbose=VERBOSE)

    def _reflect(self, criteria: str) -> str:
        """Self-evaluate the current work in the conversation history."""
        return self._send_text_only(
            f"REFLECTION TASK: {criteria}\n\n"
            "Evaluate the work done so far against the criteria above. "
            "Be strict and skeptical. Identify specific gaps, errors, or "
            "areas that need improvement. If everything is solid, say so.\n"
            "Output only your evaluation."
        )

    def _execute_teach(self, topic: str) -> str:
        """Load the lesson template and execute it with search tools."""
        if not self._lesson_skill:
            return f"Lesson skill not found for topic: {topic}"

        prompt = self._lesson_skill.build_prompt(topic)
        self.last_topic = topic
        self.in_quiz = False

        teach_history = [
            types.Content(role="user", parts=[types.Part(text=prompt)])
        ]
        return agentic_loop(self.client, teach_history, self.builtin_config, verbose=VERBOSE)

    def _execute_quiz(self, topic: str) -> str:
        """Load the quiz template and start interactive quiz mode."""
        if not self._quiz_skill:
            return f"Quiz skill not found for topic: {topic}"

        prompt = self._quiz_skill.build_prompt(topic)
        self.last_topic = topic
        self.in_quiz = True

        return self.send(prompt, config=self.custom_config)

    # ── Autonomous loop ───────────────────────────────────────────────────────

    def run(self, user_input: str) -> str:
        """Autonomous decision loop: the model decides every action."""
        invalidate_cache()

        mem   = _load_memory()
        p     = mem.get("progress", {})
        done  = p.get("lessons_done", [])
        level = _compute_level(len(done))
        xp    = p.get("total_xp", 0)

        initial_context = (
            f"USER REQUEST: {user_input}\n\n"
            f"USER LEVEL: {level} | Lessons: {len(done)}/10 | XP: {xp}\n"
            "Use check_notes or list_topics actions if you need more detail.\n\n"
            "Decide what to do first."
        )

        trace: list[dict] = [{"action": "context", "result": initial_context}]
        plan_steps: list[dict] = []
        final_answer = ""
        last_substantive = ""

        for step in range(MAX_AUTONOMOUS_STEPS):
            decision = self._route(trace)

            action    = decision.get("action", "respond")
            reasoning = decision.get("reasoning", "")

            if VERBOSE:
                preview = reasoning[:120] + ("..." if len(reasoning) > 120 else "")
                print(f"\n  [Step {step + 1}] {action}: {preview}")

            if action == "respond":
                final_answer = decision.get("message", "")
                if VERBOSE:
                    print("  [Done — delivering response]\n")
                break

            result = self._dispatch(action, decision, plan_steps)

            if action in ("teach", "search", "read_url"):
                last_substantive = result

            trace.append({
                "action": action,
                "params": {k: v for k, v in decision.items() if k not in ("reasoning", "action") and v},
                "result": result,
            })

            if action == "plan" and decision.get("plan_steps"):
                plan_steps = [{"step": s, "done": False} for s in decision["plan_steps"]]
                plan_state = "\n".join(
                    f"  {'[x]' if ps['done'] else '[ ]'} {ps['step']}"
                    for ps in plan_steps
                )
                trace[-1]["result"] = f"Plan created:\n{plan_state}"

            if action == "quiz":
                return result

        else:
            if not final_answer:
                final_answer = last_substantive or "I reached my step limit before finishing. Please try again or simplify your request."

        self.history.append(
            types.Content(role="user", parts=[types.Part(text=user_input)])
        )
        self.history.append(
            types.Content(role="model", parts=[types.Part(text=final_answer)])
        )

        return final_answer

    _ACTION_MAP: dict = {}

    def _dispatch(self, action: str, decision: dict, plan_steps: list[dict]) -> str:
        """Execute a single action and return the result string."""
        try:
            handler = self._ACTION_MAP.get(action)
            if handler:
                return handler(self, decision)
            return f"Unknown action: {action}"
        except Exception as e:
            return f"Action '{action}' failed: {e}"

    # ── History management ────────────────────────────────────────────────────

    def _trim_history(self):
        """Keep history under MAX_HISTORY Content objects."""
        if len(self.history) <= MAX_HISTORY:
            return

        keep_after = len(self.history) - MAX_HISTORY
        for i in range(keep_after, len(self.history)):
            c = self.history[i]
            if c.role == "user" and any(getattr(p, "text", None) for p in c.parts):
                self.history = self.history[i:]
                return

        self.history = self.history[len(self.history) // 2:]

    def reset(self):
        """Clear conversation history. Saved notes and progress are kept."""
        self.history: list = []
        self.in_quiz = False


# ── Dispatch handlers (outside class to avoid method call overhead) ───────

def _do_plan(agent, decision):
    return "Plan registered. Decide which step to execute next."

def _do_search(agent, decision):
    query = decision.get("query", "")
    return "No search query provided." if not query else agent._search(query)

def _do_read_url(agent, decision):
    url = decision.get("query", "")
    return "No URL provided." if not url else agent._read_url(url)

def _do_execute_code(agent, decision):
    code = decision.get("code", "")
    return "No code provided." if not code else run_python(code)

def _do_check_notes(agent, decision):
    return get_notes(decision.get("query", "overview"))

def _do_save_note(agent, decision):
    content = decision.get("content", "")
    return "No content to save." if not content else save_note(decision.get("topic", "misc"), content)

def _do_record_progress(agent, decision):
    topic = decision.get("topic", "")
    if not topic:
        return "No topic provided for progress."
    phase = decision.get("phase", "lesson_done")
    score = decision.get("score", 0)
    result = record_progress(topic, phase, int(score))
    if phase == "lesson_done":
        _log_session_event("lesson_completed", {"topic": topic})
    return result

def _do_reflect(agent, decision):
    return agent._reflect(decision.get("query", "Evaluate the quality of the previous work."))

def _do_teach(agent, decision):
    topic = decision.get("topic", "")
    return "No topic provided for teaching." if not topic else agent._execute_teach(topic)

def _do_quiz(agent, decision):
    topic = decision.get("topic", "")
    return "No topic provided for quiz." if not topic else agent._execute_quiz(topic)

TeachingAgent._ACTION_MAP = {
    "plan":            _do_plan,
    "search":          _do_search,
    "read_url":        _do_read_url,
    "execute_code":    _do_execute_code,
    "check_notes":     _do_check_notes,
    "save_note":       _do_save_note,
    "record_progress": _do_record_progress,
    "reflect":         _do_reflect,
    "teach":           _do_teach,
    "quiz":            _do_quiz,
}
