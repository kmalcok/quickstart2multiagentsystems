"""
main.py
=======
Sistemi çalıştırır: graph'ı kurar, soru alır ve ajanların adımlarını yazdırır.

Çalıştırmak için (proje kök klasöründe):
    .\\venv\\Scripts\\python.exe src\\main.py
"""

import sys

from langchain_core.messages import HumanMessage

from graph import build_graph

# Force UTF-8 output so Turkish characters print on the Windows console (cp1252).
sys.stdout.reconfigure(encoding="utf-8")


def print_header(text: str) -> None:
    """Ekrana basit bir başlık çizgisi basar."""
    print("\n" + "=" * 60)
    print(text)
    print("=" * 60)


def run_question(graph, question: str) -> None:
    """Tek bir soruyu graph üzerinden çalıştırıp akışı adım adım gösterir."""
    print_header(f"QUESTION: {question}")

    # Initial state: start with just the user's message.
    initial_state = {"messages": [HumanMessage(content=question)]}

    # stream_mode="updates": return only the changed part at each step.
    for step in graph.stream(initial_state, stream_mode="updates"):
        # Each step looks like: {"node_name": {updated_state}}
        for node_name, update in step.items():

            if node_name == "supervisor":
                # The supervisor made its "next" decision; show it.
                decision = update.get("next", "?")
                print(f"\n[SUPERVISOR] -> decision: '{decision}'")

            else:
                # A specialist produced an answer; print its last message.
                messages = update.get("messages", [])
                if messages:
                    print(f"\n[{node_name.upper()}] answer:")
                    print("   " + messages[-1].content.replace("\n", "\n   "))


def main() -> None:
    # Build the graph once, then reuse it many times.
    graph = build_graph()

    # --- 1) PREDEFINED EXAMPLES ---
    # Examples that show routing to different specialists.
    example_questions = [
        "LangGraph nedir? Kisaca anlat.",     # -> should go to researcher
        "127 ile 39'u carpip 100 ekle.",       # -> should go to math
    ]
    for question in example_questions:
        run_question(graph, question)

    # --- 2) INTERACTIVE MODE ---
    # Type your own questions. Enter 'q' to quit.
    print_header("INTERACTIVE MODE (type 'q' then Enter to quit)")
    while True:
        try:
            question = input("\nQuestion > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"q", "quit", "exit"}:
            print("Bye!")
            break
        if not question:
            continue
        run_question(graph, question)


if __name__ == "__main__":
    main()
