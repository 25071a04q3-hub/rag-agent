#!/usr/bin/env python3
"""Usage:
  python cli.py ingest docs/ report.pdf slides.pptx
  python cli.py ask "What were Q3 revenues?"
  python cli.py chat
"""
import argparse, sys
from rag import RAGAgent


def show_sources(agent):
    seen = set()
    print("\n\nSources:")
    for i, (c, s) in enumerate(agent.last_hits, 1):
        print(f"  [{i}] {c.source}{' ' + c.loc if c.loc else ''}  (sim {s:.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="rag_index")
    ap.add_argument("--embedder", default="auto", help="auto | hash | st | <hf model name>")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest").add_argument("paths", nargs="+")
    sub.add_parser("ask").add_argument("question")
    sub.add_parser("chat")
    sub.add_parser("list")
    a = ap.parse_args()
    agent = RAGAgent(a.index, a.embedder)

    if a.cmd == "ingest":
        for name, n, status in agent.ingest(a.paths):
            print(f"{name:40s} {n:5d} chunks  {status}")
    elif a.cmd == "list":
        print("\n".join(agent.store.sources()) or "(empty)")
    elif a.cmd == "ask":
        for t in agent.ask(a.question):
            print(t, end="", flush=True)
        show_sources(agent)
    else:
        print(f"Indexed: {', '.join(agent.store.sources()) or 'nothing'}\n"
              "Commands: /ingest <path>  /list  /reset  /quit")
        while True:
            try:
                q = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                continue
            if q.lower() in ("/quit", "quit", "exit", "/exit"):
                break
            if q == "/list":
                print("\n".join(agent.store.sources()))
            elif q == "/reset":
                agent.history.clear(); print("history cleared")
            elif q.startswith("/ingest "):
                for r in agent.ingest([q[8:].strip()]):
                    print(*r)
            else:
                print("agent> ", end="")
                try:
                    for t in agent.ask(q):
                        print(t, end="", flush=True)
                    show_sources(agent)
                except Exception as e:
                    print(f"\n[Error: {e}]")


if __name__ == "__main__":
    main()
