# AI Tutor — Autonomous Teaching Agent

An autonomous AI teaching agent that runs in your terminal. Powered by Google Gemini, it teaches AI/ML topics through structured lessons, adaptive quizzes, web search, code execution, and persistent memory — all orchestrated by a model-driven decision loop with no hardcoded control flow.

## Features

- **Autonomous routing** — the model decides what to do at each step (plan, search, teach, quiz, reflect, respond) via structured JSON output. No hardcoded phase sequence.
- **10-topic AI/ML curriculum** — from AI Basics to Fine-tuning, with structured lesson templates and adaptive depth.
- **Interactive quizzes** — 3-question quizzes that adapt difficulty based on your level and past scores.
- **Live web search** — searches the web and reads URLs for up-to-date information using Gemini's built-in tools.
- **Sandboxed code execution** — runs Python code in a subprocess to verify examples before showing them.
- **Persistent memory** — saves notes, tracks progress (XP, lessons, quiz scores), and logs session events to `memory.json`.
- **Self-reflection** — the agent can evaluate its own work and take corrective actions.
- **Plugin architecture** — drop a file into `tools/` or `skills/` and it's auto-discovered. No wiring needed.

## Quickstart

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Set your Gemini API key**

```bash
export GEMINI_API_KEY='your-key-here'
```

Get a free key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

**3. Run**

```bash
python tutor.py
```

## How It Works

When you type anything that isn't a client-side command, the input goes to `agent.run()` which starts an autonomous decision loop:

1. **Context** — loads your level, XP, and lesson count from memory.
2. **Route** — sends the context + execution trace to a router model that returns a structured JSON decision: `{ "reasoning": "...", "action": "search", "query": "..." }`.
3. **Dispatch** — executes the chosen action (search, teach, run code, save notes, etc.) and appends the result to the trace.
4. **Repeat** — the router sees the updated trace and decides the next action. This continues until it chooses `respond`.
5. **Deliver** — the final message is printed and the exchange is added to conversation history.

The router can take up to 20 steps (configurable), with a sliding window of the last 8 trace entries sent on each call to keep token usage bounded.

```mermaid
flowchart TD
    User -->|input| CLI["tutor.py CLI"]
    CLI -->|"exit / menu / clear / progress"| DirectResponse["Handled locally"]
    CLI -->|everything else| Agent["agent.run()"]
    Agent -->|each step| Router["Router Model"]
    Router -->|"JSON decision"| Dispatch["_dispatch()"]
    Dispatch --> Search["google_search"]
    Dispatch --> ReadURL["url_context"]
    Dispatch --> Code["run_python"]
    Dispatch --> Notes["get_notes / save_note"]
    Dispatch --> Progress["record_progress"]
    Dispatch --> Reflect["_reflect()"]
    Dispatch --> Teach["lesson skill"]
    Dispatch --> Quiz["quiz skill"]
    Router -->|"action: respond"| FinalAnswer["Return to user"]
```

## Project Structure

```
├── tutor.py              Entry point — CLI loop, display helpers
├── agent.py              TeachingAgent class, autonomous router loop, dispatch table
├── loop.py               Agentic loop — runs Gemini until plain text, handles tool calls + retries
├── config.py             API key, model name, router schema/prompt, system prompt, menu, topics
├── memory.py             JSON persistence with in-process cache, session logging, level computation
├── critique.py           Reflection and fact-checking (standalone functions for the router to call)
│
├── tools/                Auto-discovered tool functions (drop a file, it appears)
│   ├── __init__.py       Scans for `tool` variable in each .py → populates CUSTOM_TOOLS + TOOLS_MAP
│   ├── get_notes.py      Retrieve saved notes and learning history
│   ├── save_note.py      Save a concept to long-term memory
│   ├── record_progress.py  Track lessons done, quiz scores, XP
│   ├── run_python.py     Execute Python in a sandboxed subprocess
│   └── list_topics.py    List curriculum topics with completion status
│
├── skills/               Auto-discovered prompt templates (drop a file, it appears)
│   ├── __init__.py       Scans for `name` + `build_prompt` in each .py → populates SKILLS dict
│   ├── lesson.py         Structured lesson template (adaptive depth, repeat-aware)
│   ├── quiz.py           Quiz template (adaptive difficulty, retry-aware)
│   ├── papers.py         Academic paper search template
│   └── roadmap.py        Personalized learning roadmap template
│
├── requirements.txt      Python dependencies
└── .gitignore
```

## Adding a New Tool

Create a file in `tools/`, define your function with type hints and a docstring, and assign it to `tool`:

```python
# tools/summarize_text.py

def summarize_text(text: str, max_sentences: int = 3) -> str:
    """Summarize a block of text into key points.

    Args:
        text: The text to summarize.
        max_sentences: Maximum sentences in the summary.

    Returns:
        A concise summary.
    """
    sentences = text.split(". ")
    return ". ".join(sentences[:max_sentences]) + "."

tool = summarize_text
```

That's it. On next startup, `tools/__init__.py` auto-discovers it — the function appears in `CUSTOM_TOOLS` (for Gemini's tool config) and `TOOLS_MAP` (for dispatch). Gemini reads the docstring and type hints to understand when and how to call it.

To make the router aware of the new tool, add it to the `ROUTER_SCHEMA` action enum and the `ROUTER_PROMPT` in `config.py`, then add a handler to the `_ACTION_MAP` in `agent.py`.

## Adding a New Skill

Create a file in `skills/` with a `name` and a `build_prompt` function:

```python
# skills/flashcards.py

from memory import _load_memory, _compute_level

name = "flashcards"

def build_prompt(topic: str) -> str:
    """Build a flashcard generation prompt."""
    mem = _load_memory()
    done = mem["progress"].get("lessons_done", [])
    level = _compute_level(len(done))

    return f"""
FLASHCARD TASK — topic: "{topic}"
User level: {level}

Generate 5 flashcards for this topic. Each card has:
  - Front: a question or term
  - Back: a concise answer or definition

Format as a numbered list.
"""
```

On next startup, `skills/__init__.py` auto-discovers it in the `SKILLS` dict.

## Commands

| Command | What it does |
|---|---|
| `1` - `10` | Start a lesson on that topic (routed through the agent) |
| `quiz` | Start an interactive 3-question quiz on the last topic |
| `progress` | Show your level, lessons done, quiz scores, and XP |
| `menu` | Redisplay the topic menu |
| `clear` | Reset conversation history (notes and progress are kept) |
| `exit` / `quit` / `bye` | Exit the tutor |
| Anything else | Free-form question — the agent decides how to handle it |

## Configuration

All settings live in [`config.py`](config.py):

| Setting | Default | What it controls |
|---|---|---|
| `MODEL_NAME` | `gemini-2.5-flash` | Which Gemini model to use |
| `MAX_STEPS` | `15` | Max tool calls per agentic loop turn |
| `MAX_HISTORY` | `40` | Max conversation history entries before trimming |
| `MAX_AUTONOMOUS_STEPS` | `20` | Safety cap on router decision loop iterations |
| `VERBOSE` | `True` | Print internal step-by-step reasoning to terminal |

## How Memory Works

All persistent state lives in `memory.json`:

- **notes** — key-value store of topic notes saved by the agent during lessons.
- **progress** — `lessons_done` (list), `quiz_scores` (dict), `total_xp` (int).
- **session_log** — rolling log of the last 100 timestamped events.
- **topics_covered** — list of all topics the agent has interacted with.

Memory is cached in-process so multiple reads within a single request hit the cache instead of disk. The cache is invalidated at the start of each `agent.run()` call to pick up any external changes. Writes are atomic (temp file + rename) to prevent corruption.

## License

MIT
