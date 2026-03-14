"""
AI Tutor — goal-directed teaching agent.

For each lesson, the agent executes autonomously:
  get_notes() → assess level
  search_web() → find current content
  fetch_url()  → read a key paper (optional)
  → deliver structured lesson
  save_note()        → save key concepts
  record_progress()  → mark milestone (deterministic, not optional)

Then an interactive quiz runs question-by-question.
"""

import os
import json
import textwrap
from datetime import date
from google import genai
from google.genai import types

# ─── Config ──────────────────────────────────────────────────────────────────

API_KEY     = os.environ.get("GEMINI_API_KEY", "")
MEMORY_FILE = os.path.join(os.path.dirname(__file__), "memory.json")
MAX_STEPS   = 15   # max tool calls per agent turn (prevents runaway loops)
MAX_HISTORY = 40   # max Content objects in history (prevents context explosion)

SYSTEM_PROMPT = """You are a goal-directed AI teaching agent. Your job is to
execute structured lesson plans and quizzes — not just answer questions.

Built-in tools (Gemini handles these automatically):
  google_search   — use for finding current info, papers, news, documentation
  code_execution  — use to RUN and verify every code example you teach
  url_context     — use when the user gives you a URL (paper, blog, docs)

Custom tools (you call these explicitly):
  save_note(topic, content)              — save key concepts to memory
  get_notes(query)                       — recall what user already knows
  record_progress(topic, phase, score)   — ALWAYS call at lesson/quiz end

Rules:
- When given a TEACHING TASK, follow the steps in order. Do not skip steps.
- ALWAYS call record_progress() at the end of every lesson and every quiz.
- ALWAYS call get_notes() first to adapt to the user's level.
- Use google_search for every lesson — don't rely only on training data.
- ALWAYS run code examples with code_execution before showing them — never
  show code you haven't verified actually works.
- Be thorough but focused. Structure: analogy → concept → how it works → code.
"""

MENU = """
┌─────────────────────────────────────────────────┐
│  📚  AI TUTOR — Pick a lesson or ask anything    │
├─────────────────────────────────────────────────┤
│  1. AI Basics & History                          │
│  2. Neural Networks & Deep Learning              │
│  3. Transformers & Attention Mechanism           │
│  4. LLMs — Training, RLHF, Scaling              │
│  5. Prompt Engineering                           │
│  6. Tools & Function Calling                     │
│  7. RAG & Vector Databases                       │
│  8. Building with APIs (hands-on code)           │
│  9. Multi-Agent Systems & MCP                   │
│  10. Fine-tuning & Evaluations                   │
├─────────────────────────────────────────────────┤
│  quiz      test yourself on last topic           │
│  papers    find latest papers on last topic      │
│  progress  show your learning progress           │
│  roadmap   get a personalized next-steps plan    │
│  clear     new session (keeps saved notes)       │
│  exit      quit                                  │
└─────────────────────────────────────────────────┘"""

TOPIC_NAMES = {
    "1": "AI Basics & History",
    "2": "Neural Networks",
    "3": "Transformers & Attention",
    "4": "Large Language Models",
    "5": "Prompt Engineering",
    "6": "Tools & Function Calling",
    "7": "RAG & Vector Databases",
    "8": "Building with AI APIs",
    "9": "Multi-Agent Systems",
    "10": "Fine-tuning & Evaluations",
}


# ─── Custom tools ────────────────────────────────────────────────────────────
# search_web and fetch_url are replaced by Gemini built-ins:
#   google_search  →  real-time Google Search (grounded in sources)
#   url_context    →  fetch and read any URL the user mentions
#   code_execution →  run Python code server-side to verify examples

def save_note(topic: str, content: str) -> str:
    """Save a key concept or insight to long-term memory.

    Args:
        topic:   Short label (e.g. "transformers_key_points").
        content: Content to save.

    Returns:
        Confirmation message.
    """
    try:
        mem = _load_memory()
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
        # Ensure all required keys exist (handles empty progress dict too)
        p = mem.setdefault("progress", {})
        p.setdefault("lessons_done", [])
        p.setdefault("quiz_scores", {})
        p.setdefault("total_xp", 0)
        if phase == "lesson_done":
            if topic not in p["lessons_done"]:
                p["lessons_done"].append(topic)
                p["total_xp"] = p.get("total_xp", 0) + 10
        elif phase == "quiz_done":
            p["quiz_scores"][topic] = score
            p["total_xp"] = p.get("total_xp", 0) + score * 5
            if topic not in p["lessons_done"]:
                p["lessons_done"].append(topic)

        if topic not in mem["topics_covered"]:
            mem["topics_covered"].append(topic)

        _save_memory(mem)
        done = len(p["lessons_done"])
        xp   = p.get("total_xp", 0)
        return f"Progress saved ✅ — {topic} {phase}. Total lessons: {done}/10. XP: {xp}."
    except Exception as e:
        return f"Could not record progress: {e}"


# ─── Memory helpers ───────────────────────────────────────────────────────────

def _load_memory() -> dict:
    try:
        with open(MEMORY_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"topics_covered": [], "notes": {}, "progress": {}}


def _save_memory(mem: dict):
    with open(MEMORY_FILE, "w") as f:
        json.dump(mem, f, indent=2)


def _compute_level(lessons_done: int) -> str:
    if lessons_done == 0:
        return "new learner"
    if lessons_done < 3:
        return "beginner"
    if lessons_done < 7:
        return "intermediate"
    return "advanced"


# ─── Agentic loop (fixed) ────────────────────────────────────────────────────

# Custom tools — executed client-side by our agentic loop
CUSTOM_TOOLS = [save_note, get_notes, record_progress]
TOOLS_MAP    = {fn.__name__: fn for fn in CUSTOM_TOOLS}

# Built-in Gemini tools — executed server-side, transparent to our loop
BUILTIN_TOOLS = [
    types.Tool(google_search=types.GoogleSearch()),   # real-time Google Search
    types.Tool(code_execution=types.ToolCodeExecution()),  # run Python server-side
    types.Tool(url_context=types.UrlContext()),        # fetch any URL
]


def agentic_loop(
    client:  genai.Client,
    history: list,
    config:  types.GenerateContentConfig,
    verbose: bool = True,
) -> str:
    """
    Manual agentic loop — runs until Gemini returns a plain text response.

    Fix 1: checks response.candidates before indexing (no more IndexError).
    Fix 2: called only after history is trimmed (no context explosion).
    """
    step = 0

    while step < MAX_STEPS:
        step += 1

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=history,
            config=config,
        )

        # FIX 1: guard against empty candidates (safety blocks, quota errors)
        if not response.candidates:
            reason = getattr(response, "prompt_feedback", "unknown reason")
            return f"⚠️  No response from model ({reason}). Try rephrasing."

        model_turn = response.candidates[0].content
        history.append(model_turn)

        # Collect function calls from this response
        fn_calls = [p.function_call for p in model_turn.parts if p.function_call is not None]

        # No tool calls → final answer
        if not fn_calls:
            return response.text or ""

        # Execute each tool
        if verbose:
            print(f"\n  ┌─ Step {step}: {len(fn_calls)} tool call(s)")

        result_parts = []
        for fc in fn_calls:
            args     = dict(fc.args)
            fn       = TOOLS_MAP.get(fc.name)

            if verbose:
                args_str = ", ".join(f"{k}={repr(v)[:50]}" for k, v in args.items())
                print(f"  │  🔧 {fc.name}({args_str})")

            result = fn(**args) if fn else f"Unknown tool: {fc.name}"

            if verbose:
                preview = str(result).replace("\n", " ")[:100]
                print(f"  │  ✅ {preview}{'...' if len(str(result)) > 100 else ''}")

            result_parts.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        name=fc.name,
                        response={"result": result},
                    )
                )
            )

        if verbose:
            print(f"  └─ returning {len(result_parts)} result(s) to model\n")

        # All tool results go back as a single user turn
        history.append(types.Content(role="user", parts=result_parts))

    return "⚠️  Reached max steps — the agent may be stuck. Try 'clear' and ask again."


# ─── Teaching agent ───────────────────────────────────────────────────────────

class TeachingAgent:
    def __init__(self):
        self.client     = genai.Client(api_key=API_KEY)
        self.config     = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=BUILTIN_TOOLS + CUSTOM_TOOLS,  # built-ins + our custom tools
            temperature=0.7,
        )
        self.last_topic = ""
        self.in_quiz    = False
        self.reset()

    # ── Core send ─────────────────────────────────────────────────────────────

    def send(self, message: str, verbose: bool = True) -> str:
        """Trim history, append user message, run agentic loop, return response."""
        self._trim_history()
        self.history.append(
            types.Content(role="user", parts=[types.Part(text=message)])
        )
        return agentic_loop(self.client, self.history, self.config, verbose)

    # ── Lesson ────────────────────────────────────────────────────────────────

    def teach(self, topic: str) -> str:
        """Send a goal-directed lesson task. Agent executes all steps autonomously."""
        mem    = _load_memory()
        p      = mem.get("progress", {})
        done   = p.get("lessons_done", [])
        scores = p.get("quiz_scores", {})
        level  = _compute_level(len(done))
        today  = date.today().isoformat()

        already_done = "✅ Already completed" if topic in done else "Not yet covered"
        score_note   = f"Last quiz score: {scores.get(topic, 'not taken')}/3" if topic in scores else ""

        task = f"""
TEACHING TASK — execute these steps in order for topic: "{topic}"

User profile:
  Level: {level}
  Lessons completed: {', '.join(done) or 'none'}
  This topic: {already_done}. {score_note}
  Date: {today}

Steps:
1. Call get_notes("overview") — read user's history, adapt your depth and examples.
2. Use google_search to find 1-2 current sources on "{topic} 2024 2025".
3. (Optional) If you find a key paper or doc URL, use url_context to read it.
4. Deliver a complete, structured lesson:
     • Hook — one surprising fact or analogy to make it memorable
     • Concept — what it is and why it exists
     • How it works — technical depth, internals, step by step
     • Code example — write it, use code_execution to RUN it, show the output
     • One real-world application
5. Call save_note("{topic}_lesson_{today}", "<3-5 bullet points of what you taught>")
6. Call record_progress("{topic}", "lesson_done", 0)
7. End your response with exactly this line:
   "Lesson complete ✅  Type 'quiz' to test yourself, or ask me anything."
"""
        self.last_topic = topic
        self.in_quiz    = False
        return self.send(task)

    # ── Quiz ──────────────────────────────────────────────────────────────────

    def start_quiz(self, topic: str) -> str:
        """Begin an interactive 3-question quiz. Returns the first question."""
        self.in_quiz    = True
        self.last_topic = topic
        return self.send(
            f"Start a 3-question quiz on {topic}. "
            "Ask question 1 now. Wait for my answer before asking question 2. "
            "After all 3 answers: give a final score, then call "
            f"record_progress('{topic}', 'quiz_done', <score 0-3>)."
        )

    # ── History management (FIX 2) ────────────────────────────────────────────

    def _trim_history(self):
        """
        Keep history under MAX_HISTORY Content objects.
        Only trims at a 'user sends text' boundary so we never break
        a tool-call sequence mid-flight.
        """
        if len(self.history) <= MAX_HISTORY:
            return

        # Walk forward until we find a user turn that contains real text
        # (not a tool_result turn), then trim everything before it
        keep_after = len(self.history) - MAX_HISTORY
        for i in range(keep_after, len(self.history)):
            c = self.history[i]
            if c.role == "user" and any(
                getattr(p, "text", None) for p in c.parts
            ):
                self.history = self.history[i:]
                return

    def reset(self):
        """Clear conversation history. Saved notes and progress are kept."""
        self.history: list = []
        self.in_quiz       = False


# ─── Display helpers ─────────────────────────────────────────────────────────

def print_response(text: str):
    print("\n🤖  TUTOR:\n")
    in_code = False
    for line in text.split("\n"):
        if line.startswith("```"):
            in_code = not in_code
            print(line)
        elif in_code or line.startswith("    "):
            print(line)
        elif not line.strip():
            print()
        else:
            print(textwrap.fill(line, width=82, subsequent_indent="   ") if len(line) > 82 else line)
    print("\n" + "─" * 60)


def print_welcome(agent: TeachingAgent):
    # FIX 3: no fake user message on startup — read progress directly from file
    mem    = _load_memory()
    p      = mem.get("progress", {})
    done   = p.get("lessons_done", [])
    xp     = p.get("total_xp", 0)
    level  = _compute_level(len(done))

    print("\n" + "=" * 60)
    print("  🧠  AI TUTOR — Learn AI, LLMs, Agents & Tools")
    print("  Powered by Gemini • Searches web • Reads papers • Remembers you")
    print("=" * 60)

    if not done:
        print("\n  Welcome! No lessons completed yet.")
        print("  Pick a number from the menu below to start your first lesson.")
    else:
        scores = p.get("quiz_scores", {})
        print(f"\n  Welcome back! Level: {level} | Lessons: {len(done)}/10 | XP: {xp}")
        print(f"  Completed: {', '.join(done)}")
        if scores:
            avg = sum(scores.values()) / len(scores)
            print(f"  Quiz average: {avg:.1f}/3")
    print(MENU)


# ─── Main loop ───────────────────────────────────────────────────────────────

def main():
    if not API_KEY:
        print("❌  Set GEMINI_API_KEY first:\n   export GEMINI_API_KEY='your-key-here'")
        return

    agent = TeachingAgent()
    print_welcome(agent)

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! Keep learning 🚀")
            break

        if not user_input:
            continue

        cmd = user_input.lower().strip()

        # ── Commands ──────────────────────────────────────────────────────────
        if cmd in ("exit", "quit", "bye"):
            print("\nGoodbye! Keep learning 🚀")
            break

        elif cmd == "menu":
            print(MENU)
            continue

        elif cmd == "clear":
            agent.reset()
            print("\n✅  Session cleared. Progress and notes are still saved.\n")
            continue

        elif cmd == "progress":
            mem    = _load_memory()
            p      = mem.get("progress", {})
            done   = p.get("lessons_done", [])
            scores = p.get("quiz_scores", {})
            xp     = p.get("total_xp", 0)
            print(f"\n📊  Progress Report")
            print(f"    Level:    {_compute_level(len(done))}")
            print(f"    Lessons:  {len(done)}/10 — {', '.join(done) or 'none'}")
            print(f"    Scores:   {scores or 'no quizzes taken'}")
            print(f"    XP:       {xp}\n")
            continue

        elif cmd == "quiz":
            topic = agent.last_topic
            if not topic:
                print("  Pick a lesson first (type a number), then 'quiz'.\n")
                continue
            print(f"⏳  Starting quiz on {topic}...", end="\r")
            try:
                response = agent.start_quiz(topic)
                print_response(response)
            except Exception as e:
                print(f"\n❌  {e}\n")
            continue

        elif cmd == "papers":
            topic   = agent.last_topic or "large language models"
            message = (
                f"Search for the 3 most important recent papers on {topic}. "
                "For each: title, what problem it solves, key finding, why I should read it. "
                "Fetch the abstract of at least one."
            )

        elif cmd == "roadmap":
            message = (
                "Look at my notes and progress, then give me a personalized roadmap. "
                "What should I learn next and in what order? Be specific."
            )

        elif user_input in TOPIC_NAMES:
            # ── Lesson mode — agent runs autonomously ──────────────────────
            topic = TOPIC_NAMES[user_input]
            print(f"\n⏳  Starting lesson: {topic}  (the agent will search & plan autonomously)\n")
            try:
                response = agent.teach(topic)
                print_response(response)
            except Exception as e:
                print(f"\n❌  {e}\n")
                if "quota" in str(e).lower() or "429" in str(e):
                    print("   Rate limited — wait a moment.\n")
            continue

        else:
            # ── Free-form chat ─────────────────────────────────────────────
            message = user_input
            # Track last topic from keywords (for quiz/papers commands)
            kw = {
                "agent": "Multi-Agent Systems", "llm": "Large Language Models",
                "transformer": "Transformers & Attention", "attention": "Transformers & Attention",
                "prompt": "Prompt Engineering", "rag": "RAG & Vector Databases",
                "tool": "Tools & Function Calling", "neural": "Neural Networks",
                "fine-tun": "Fine-tuning & Evaluations", "embed": "RAG & Vector Databases",
                "vector": "RAG & Vector Databases", "rlhf": "Large Language Models",
            }
            for word, topic in kw.items():
                if word in cmd:
                    agent.last_topic = topic
                    break

        print("⏳  Thinking...", end="\r")
        try:
            response = agent.send(message)
            print_response(response)
        except Exception as e:
            print(f"\n❌  {e}\n")
            if "quota" in str(e).lower() or "429" in str(e):
                print("   Rate limited — wait a moment.\n")
            elif "api_key" in str(e).lower() or "401" in str(e):
                print("   Invalid API key — check GEMINI_API_KEY.\n")


if __name__ == "__main__":
    main()
