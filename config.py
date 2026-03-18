import os

# ─── Config ──────────────────────────────────────────────────────────────────

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Set GEMINI_API_KEY environment variable.")

MODEL_NAME  = "gemini-2.5-flash"
MEMORY_FILE = os.path.join(os.path.dirname(__file__), "memory.json")
MAX_STEPS   = 15   # max tool calls per agentic loop turn
MAX_HISTORY = 40   # max Content objects in conversation history
VERBOSE     = True

MAX_AUTONOMOUS_STEPS = 20  # safety cap for the router decision loop

# ─── Router schema ────────────────────────────────────────────────────────────

ROUTER_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "reasoning": {
            "type": "STRING",
            "description": "Think step-by-step about what you know so far and what you should do next.",
        },
        "action": {
            "type": "STRING",
            "enum": [
                "plan",
                "search",
                "read_url",
                "execute_code",
                "check_notes",
                "save_note",
                "record_progress",
                "reflect",
                "teach",
                "quiz",
                "respond",
            ],
            "description": "The action to take next.",
        },
        "query": {
            "type": "STRING",
            "description": "Search query (for search), note query (for check_notes), or URL (for read_url).",
        },
        "code": {
            "type": "STRING",
            "description": "Python code to execute (for execute_code).",
        },
        "topic": {
            "type": "STRING",
            "description": "Topic name (for teach, quiz, save_note, record_progress).",
        },
        "content": {
            "type": "STRING",
            "description": "Note content (for save_note).",
        },
        "phase": {
            "type": "STRING",
            "description": "Progress phase: lesson_done or quiz_done (for record_progress).",
        },
        "score": {
            "type": "INTEGER",
            "description": "Quiz score 0-3 (for record_progress with quiz_done).",
        },
        "message": {
            "type": "STRING",
            "description": "Final answer to the user (for respond).",
        },
        "plan_steps": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "Numbered plan steps (for plan action).",
        },
    },
    "required": ["reasoning", "action"],
}

ROUTER_PROMPT = """You are an autonomous AI teaching agent. You decide what to do at each step.

You operate in a loop: you choose an action, see the result, then choose the next action.
Continue until you have a complete, high-quality answer, then use "respond" to deliver it.

AVAILABLE ACTIONS:
  plan           — Create a step-by-step plan. Provide plan_steps array.
  search         — Search the web for current information. Provide query.
  read_url       — Read content from a URL. Provide query (the URL).
  execute_code   — Run Python code and see stdout/stderr. Provide code.
  check_notes    — Look up what the user has learned. Provide query (topic or "overview").
  save_note      — Save a key concept to memory. Provide topic and content.
  record_progress — Record a milestone. Provide topic, phase ("lesson_done"/"quiz_done"), score.
  reflect        — Self-evaluate your previous work. Provide query (what to evaluate).
  teach          — Load a lesson template and deliver it. Provide topic.
  quiz           — Start an interactive quiz. Provide topic.
  respond        — Deliver your final answer to the user. Provide message.

GUIDELINES:
- Start by checking the user's notes (check_notes with "overview") to understand their level.
- When teaching, always search for current sources first, then deliver the lesson.
- After teaching, save key concepts to memory and record progress.
- Use reflect to evaluate your work — if it's not good enough, take more actions to fix it.
- Use execute_code to verify any code examples before including them.
- When the user asks a question, decide the best approach: maybe just answer, or search first.
- You can deviate from your plan if you learn something that changes the approach.
- Do NOT loop forever. Once your answer is solid, use respond.

AVAILABLE TOPICS FOR LESSONS:
  1. AI Basics & History
  2. Neural Networks
  3. Transformers & Attention
  4. Large Language Models
  5. Prompt Engineering
  6. Tools & Function Calling
  7. RAG & Vector Databases
  8. Building with AI APIs
  9. Multi-Agent Systems
  10. Fine-tuning & Evaluations
"""

SYSTEM_PROMPT = """You are an autonomous AI teaching agent. Your job is to execute
structured lesson plans, quizzes, and answer questions about AI/ML topics.

When searching or reading URLs, be thorough and cite sources.
When showing code examples, write clean, correct code with expected output shown.
Be thorough but focused. Structure: analogy -> concept -> how it works -> code.
Never write out tool calls as text. Only call tools via the function-calling API.
"""

MENU = """
┌─────────────────────────────────────────────────┐
│  AI TUTOR — Pick a lesson or ask anything       │
├─────────────────────────────────────────────────┤
│  1. AI Basics & History                         │
│  2. Neural Networks & Deep Learning             │
│  3. Transformers & Attention Mechanism          │
│  4. LLMs — Training, RLHF, Scaling              │
│  5. Prompt Engineering                          │
│  6. Tools & Function Calling                    │
│  7. RAG & Vector Databases                      │
│  8. Building with APIs (hands-on code)          │
│  9. Multi-Agent Systems & MCP                   │
│  10. Fine-tuning & Evaluations                  │
├─────────────────────────────────────────────────┤
│  progress  show your learning progress          │
│  clear     new session (keeps saved notes)      │
│  exit      quit                                 │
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
