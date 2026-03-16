"""
AI Tutor — Level 3 goal-directed teaching agent.

Level 3 architecture: Plan → Execute → Reflect → Improve (if needed)

The Gemini API cannot mix built-in tools (google_search, url_context) with
custom function calling (save_note, get_notes, record_progress) in one request.
Three separate configs handle this:
  builtin_config — search/URL tools for research and teaching
  custom_config  — memory tools for notes, progress, and quiz scoring
  text_config    — no tools for planning and reflection phases
"""

import textwrap
from config import API_KEY, MENU, TOPIC_NAMES
from memory import _load_memory, _compute_level
from agent import TeachingAgent

# ─── Display helpers ─────────────────────────────────────────────────────────

def print_response(text: str):
    print("\nTUTOR:\n")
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
    print("\n" + "-" * 60)


def print_welcome():
    mem   = _load_memory()
    p     = mem.get("progress", {})
    done  = p.get("lessons_done", [])
    xp    = p.get("total_xp", 0)
    level = _compute_level(len(done))

    print("\n" + "=" * 60)
    print("  AI TUTOR — Level 3 Agent")
    print("  Plan -> Execute -> Reflect -> Improve")
    print("  Powered by Gemini — searches web, reads papers, remembers you")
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
        print("Set GEMINI_API_KEY first:\n   export GEMINI_API_KEY='your-key-here'")
        return

    agent = TeachingAgent()
    print_welcome()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! Keep learning")
            break

        if not user_input:
            continue

        cmd = user_input.lower().strip()

        if cmd in ("exit", "quit", "bye"):
            print("\nGoodbye! Keep learning")
            break

        elif cmd == "menu":
            print(MENU)
            continue

        elif cmd == "clear":
            agent.reset()
            print("\nSession cleared. Progress and notes are still saved.\n")
            continue

        elif cmd == "progress":
            mem    = _load_memory()
            p      = mem.get("progress", {})
            done   = p.get("lessons_done", [])
            scores = p.get("quiz_scores", {})
            xp     = p.get("total_xp", 0)
            print(f"\nProgress Report")
            print(f"  Level:    {_compute_level(len(done))}")
            print(f"  Lessons:  {len(done)}/10 — {', '.join(done) or 'none'}")
            print(f"  Scores:   {scores or 'no quizzes taken'}")
            print(f"  XP:       {xp}\n")
            continue

        elif cmd == "quiz":
            topic = agent.last_topic
            if not topic:
                print("  Pick a lesson first (type a number), then 'quiz'.\n")
                continue
            print(f"Starting quiz on {topic}...")
            try:
                response = agent.start_quiz(topic)
                print_response(response)
            except Exception as e:
                print(f"\n{e}\n")
            continue

        elif cmd == "papers":
            topic   = agent.last_topic or "large language models"
            message = (
                f"Search for the 3 most important recent papers on {topic}. "
                "For each: title, what problem it solves, key finding, why I should read it. "
                "Fetch the abstract of at least one."
            )
            print("Thinking...")
            try:
                response = agent.run(message)
                print_response(response)
            except Exception as e:
                print(f"\n{e}\n")
            continue

        elif cmd == "roadmap":
            message = (
                "Look at my notes and progress, then give me a personalized roadmap. "
                "What should I learn next and in what order? Be specific."
            )
            print("Thinking...")
            try:
                response = agent.run(message)
                print_response(response)
            except Exception as e:
                print(f"\n{e}\n")
            continue

        elif user_input in TOPIC_NAMES:
            topic = TOPIC_NAMES[user_input]
            print(f"\nStarting lesson: {topic}  (Level 3 agent — plan, execute, reflect)\n")
            try:
                response = agent.teach(topic)
                print_response(response)
            except Exception as e:
                print(f"\n{e}\n")
                if "quota" in str(e).lower() or "429" in str(e):
                    print("   Rate limited — wait a moment.\n")
            continue

        elif agent.in_quiz:
            # Quiz answers go directly to the model — no Level 3 planning overhead.
            # Uses custom_config so record_progress can be called when quiz ends.
            print("Thinking...")
            try:
                response = agent.send(user_input, config=agent.custom_config)
                print_response(response)
            except Exception as e:
                print(f"\n{e}\n")

        else:
            # Free-form chat — full Level 3 loop with built-in search tools.
            # Track last_topic from keywords for quiz/papers contextual commands.
            kw = {
                "agent": "Multi-Agent Systems", "llm": "Large Language Models",
                "transformer": "Transformers & Attention", "attention": "Transformers & Attention",
                "prompt": "Prompt Engineering", "rag": "RAG & Vector Databases",
                "tool": "Tools & Function Calling", "neural": "Neural Networks",
                "fine-tun": "Fine-tuning & Evaluations", "embed": "RAG & Vector Databases",
                "vector": "RAG & Vector Databases", "rlhf": "Large Language Models",
            }
            for word, matched_topic in kw.items():
                if word in cmd:
                    agent.last_topic = matched_topic
                    break

            print("Thinking...")
            try:
                response = agent.run(user_input)
                print_response(response)
            except Exception as e:
                print(f"\n{e}\n")
                if "quota" in str(e).lower() or "429" in str(e):
                    print("   Rate limited — wait a moment.\n")
                elif "api_key" in str(e).lower() or "401" in str(e):
                    print("   Invalid API key — check GEMINI_API_KEY.\n")


if __name__ == "__main__":
    main()
