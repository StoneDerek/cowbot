"""The `cowbot` command."""

import argparse
import json
import socket
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

from cohere.core.api_error import ApiError
from httpx import TransportError

from cowbot.config import QUESTIONS, SCRAPED, URLS, ConfigError, load_settings
from cowbot.errors import friendly
from cowbot.evaluate import evaluate
from cowbot.index import ensure_index, rebuild_index
from cowbot.rag import MAX_TURNS, NOTICE, Turn, create_bot
from cowbot.scrape import scrape, scrape_client
from cowbot.web import create_app

HOST = "127.0.0.1"


@dataclass(frozen=True)
class Command:
    help: str
    run: Callable[[argparse.Namespace], int]
    add_arguments: Callable[[argparse.ArgumentParser], None] = lambda parser: None


def run_scrape(args: argparse.Namespace) -> int:
    urls = URLS.read_text(encoding="utf-8").split()
    with scrape_client() as client:
        failures = scrape(urls, SCRAPED, client, wait=time.sleep)
    print(f"Saved {len(urls) - len(failures)} of {len(urls)} pages.")
    if not failures:
        print('Next, run "cowbot index".')
        return 0
    print("These pages were not saved:", file=sys.stderr)
    for url, reason in failures:
        print(f"- {url}: {reason}", file=sys.stderr)
    return 1


def run_index(args: argparse.Namespace) -> int:
    rebuild_index(load_settings())
    print('Index built. Start the chatbot with "cowbot serve".')
    return 0


def run_chat(args: argparse.Namespace) -> int:
    bot = create_bot(load_settings())
    print(f'\n{NOTICE}\nType "exit" to leave.')
    history: list[Turn] = []
    while True:
        try:
            question = input("\nYou: ").strip()
            if question.lower() in ("exit", "quit"):
                return 0
            if not question:
                continue
            answer = bot.ask(question, history)
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        print(f"\nCowBot: {answer.text}")
        if answer.sources:
            print("\nPages searched:")
            for source in answer.sources:
                print(f"- {source.title} (checked {source.checked}): {source.url}")
        if answer.status == "ok":
            history = [*history, Turn(question, answer.text)][-MAX_TURNS:]


def add_serve_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--port", type=int, default=8000, help="default: 8000")


def run_serve(args: argparse.Namespace) -> int:
    settings = load_settings()
    try:
        socket.create_server((HOST, args.port)).close()
    except OSError:
        print(
            f"Port {args.port} is in use. Try: cowbot serve --port {args.port + 1}",
            file=sys.stderr,
        )
        return 1
    app = create_app(create_bot(settings), settings.secret_key)
    print(f"Open http://localhost:{args.port} in your browser. Press Ctrl-C to stop.")
    app.run(host=HOST, port=args.port, debug=False)
    return 0


def run_eval(args: argparse.Namespace) -> int:
    index = ensure_index(load_settings())
    if index.source == "sample":
        raise ConfigError(
            'Eval needs the full index. Run "cowbot scrape" and "cowbot index" first.'
        )
    result = evaluate(json.loads(QUESTIONS.read_text(encoding="utf-8")), index.search)
    print(f"The right page was found for {result.hits} of {result.total} questions.")
    if result.misses:
        print("Missed:")
        for question in result.misses:
            print(f"- {question}")
    return 0


COMMANDS: dict[str, Command] = {
    "serve": Command("Start the chat page.", run_serve, add_serve_arguments),
    "chat": Command("Chat in the terminal.", run_chat),
    "scrape": Command("Download the pages listed in data/urls.txt.", run_scrape),
    "index": Command("Build the search index from the scraped pages.", run_index),
    "eval": Command("Check how often the search finds the right page.", run_eval),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cowbot", description="A chatbot about cows.")
    commands = parser.add_subparsers(dest="command", metavar="command")
    for name, command in COMMANDS.items():
        command.add_arguments(commands.add_parser(name, help=command.help))
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return COMMANDS[args.command].run(args)
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 1
    except (ApiError, TransportError) as error:
        print(friendly(error), file=sys.stderr)
        return 1
