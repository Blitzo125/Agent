import os

# ─── Config ──────────────────────────────────────────────────────────────────

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Set GEMINI_API_KEY environment variable.")
MODEL_NAME  = "gemini-2.5-flash"
MEMORY_FILE = os.path.join(os.path.dirname(__file__), "memory.json")
MAX_STEPS   = 15   # max tool calls per agent turn
MAX_HISTORY = 40   # max Content objects in history

# Level 3 settings
VERBOSE                 = True
REFLECTION_ENABLED      = True
MAX_REFLECTION_ATTEMPTS = 3
CRITIQUE_MODE           = True

SYSTEM_PROMPT = """You are a Level 3 autonomous AI teaching agent. You plan, execute,
reflect, and improve. Your job is to execute structured lesson plans and quizzes —
not just answer questions.

Built-in tools (available in research/teaching mode):
  google_search   — use for finding current info, papers, news, documentation
  url_context     — use when the user gives you a URL (paper, blog, docs)

Memory tools (available in memory/quiz mode):
  save_note(topic, content)              — save key concepts to memory
  get_notes(query)                       — recall what user already knows
  record_progress(topic, phase, score)   — ALWAYS call at lesson/quiz end

Rules:
- When given a TEACHING TASK, follow the steps in order. Do not skip steps.
- Use google_search for every lesson — don't rely only on training data.
- When showing code examples, write clean, correct code with expected output shown.
- Be thorough but focused. Structure: analogy → concept → how it works → code.
- Never write COMPLETE or INCOMPLETE in a teaching response — those words are only
  used when you are explicitly asked to evaluate a previous response.
- Never write out tool calls as text. Only call tools via the function-calling API.
"""

MENU = """
┌─────────────────────────────────────────────────┐
│  AI TUTOR — Pick a lesson or ask anything        │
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
