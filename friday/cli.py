"""Command line: `friday` (chat), `friday ask "..."`, `friday status`, `friday serve`."""
from __future__ import annotations

import argparse
import sys

from . import __version__, create_friday
from .providers import ProviderError

BANNER = r"""
  ███████ ██████  ██ ██████   █████  ██    ██
  ██      ██   ██ ██ ██   ██ ██   ██  ██  ██
  █████   ██████  ██ ██   ██ ███████   ████
  ██      ██   ██ ██ ██   ██ ██   ██    ██
  ██      ██   ██ ██ ██████  ██   ██    ██
"""

HELP = """Commands:
  /use <mode>   auto | council | private | claude | openai | gemini | groq | local | local-server
  /status       show which models are ready
  /clear        forget the conversation
  /help         show this help
  /exit         quit"""


def print_status(friday) -> None:
    for name, p in friday.providers.items():
        mark = "ready" if p.available() else "not set up"
        print(f"  {name:<13} {p.label:<32} {mark}")


def chat(friday) -> None:
    print(BANNER)
    print(f"  FRIDAY v{__version__}. Mode: {friday.mode}. Type /help for commands.\n")
    print_status(friday)
    print()
    while True:
        try:
            line = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line[1:].partition(" ")
            if cmd in ("exit", "quit"):
                print("Goodbye.")
                return
            if cmd == "help":
                print(HELP)
            elif cmd == "status":
                print_status(friday)
            elif cmd == "clear":
                friday.reset()
                print("Conversation cleared.")
            elif cmd == "use":
                try:
                    friday.set_mode(arg.strip())
                    print(f"Mode set to {friday.mode}.")
                except ValueError as e:
                    print(e)
            else:
                print("Unknown command. " + HELP)
            continue
        try:
            reply = friday.ask(line)
        except ProviderError as e:
            print(f"friday ! {e}")
            continue
        print(f"\nfriday [{reply.provider}] > {reply.text}\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="friday",
        description="FRIDAY: one assistant for Claude, ChatGPT, Gemini, Groq and local LLMs.")
    parser.add_argument("--mode", default="auto",
                        help="auto, council, private, or a provider name")
    sub = parser.add_subparsers(dest="command")
    ask = sub.add_parser("ask", help="ask one question and exit")
    ask.add_argument("prompt", nargs="+")
    sub.add_parser("status", help="show which models are ready")
    serve = sub.add_parser("serve", help="start the local web UI")
    serve.add_argument("--port", type=int, default=8765)
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    friday = create_friday()
    try:
        friday.set_mode(args.mode)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2

    if args.command == "status":
        print_status(friday)
        return 0
    if args.command == "ask":
        try:
            reply = friday.ask(" ".join(args.prompt))
        except ProviderError as e:
            print(e, file=sys.stderr)
            return 1
        print(reply.text)
        return 0
    if args.command == "serve":
        from .web import serve as run_server
        run_server(friday, args.port)
        return 0
    chat(friday)
    return 0


if __name__ == "__main__":
    sys.exit(main())
