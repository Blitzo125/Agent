"""AI Tutor — entry point and CLI.

Autonomous agent architecture: the model decides what actions to take.
Only client-side commands (exit, clear, progress, menu) are handled here.
Everything else goes through agent.run() — the model routes it.
"""

import textwrap
from config import API_KEY, MENU
from memory import _load_memory, _compute_level
from agent import TeachingAgent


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
    print("\n" + "─" * 51)


def print_welcome():
    mem   = _load_memory()
    p     = mem.get("progress", {})
    done  = p.get("lessons_done", [])
    xp    = p.get("total_xp", 0)
    level = _compute_level(len(done))

    print("\n" + "=" * 60)
    print("  AI TUTOR — Autonomous Agent")
    print("  Powered by Gemini — searches, codes, reflects, remembers")
    print("=" * 60)

    if not done:
        print("\n  Welcome! No lessons completed yet.")
        print("  Pick a number, ask a question, or say anything.")
    else:
        scores = p.get("quiz_scores", {})
        print(f"\n  Welcome back! Level: {level} | Lessons: {len(done)}/10 | XP: {xp}")
        print(f"  Completed: {', '.join(done)}")
        if scores:
            avg = sum(scores.values()) / len(scores)
            print(f"  Quiz average: {avg:.1f}/3")
    print(MENU)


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

        # Client-side commands — no LLM needed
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

        # Quiz mode: answers go directly to the model with custom_config
        elif agent.in_quiz:
            print("Thinking...")
            try:
                response = agent.send(user_input, config=agent.custom_config)
                print_response(response)
            except Exception as e:
                print(f"\n{e}\n")
            continue

        # Everything else: the autonomous agent decides what to do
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
