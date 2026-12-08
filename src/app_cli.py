"""Command-line chat for the Parivahan FAQ assistant.

Run from the repository root:  python -m src.app_cli [--debug] [--session ID]
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import uuid
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.orchestrator import Orchestrator, Reply
from src.session import SessionStore

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_DIR = "embeddings_chunks"
DEFAULT_SESSION_DIR = "evidence/sessions"
REQUIRED_INDEX_FILES = ("embeddings.npy", "chunks.jsonl")
REBUILD_COMMAND = "python src/build_index.py --pdf_dir docs --out_dir embeddings_chunks (see README)"

WORKING_NOTICE_DELAY = 3.0

EXIT_INDEX_MISSING = 2
EXIT_PIPELINE_UNAVAILABLE = 3

HELP_TEXT = (
    "Commands:\n"
    "  /help    show this help\n"
    "  /reset   forget the current service and start a fresh conversation\n"
    "  /debug   toggle routing and retrieval details\n"
    "  /quit    leave the app"
)


def index_dir() -> Path:
    path = Path(os.getenv("INDEX_DIR", DEFAULT_INDEX_DIR))
    return path if path.is_absolute() else REPO_ROOT / path


def missing_index_files(directory: Path) -> list[str]:
    return [name for name in REQUIRED_INDEX_FILES if not (directory / name).is_file()]


def print_reply(reply: Reply, debug: bool) -> None:
    print(f"\nAssistant> {reply.text}")
    if debug:
        d = reply.debug
        parts = [f"action={reply.action}", f"intent={d.get('intent')}", f"service={d.get('service')}"]
        if d.get("rewritten"):
            parts.append(f"rewritten_query={d.get('query')!r}")
        if "top_score" in d:
            parts.append(f"top_score={d['top_score']} (threshold {d['min_score']})")
        if d.get("pii_types"):
            parts.append(f"masked={d['pii_types']}")
        if d.get("injection_flagged"):
            parts.append("injection_flagged=True")
        print("[debug] " + "  ".join(parts))
        if d.get("retrieved"):
            print("[debug] retrieved: " + ", ".join(f"{cid}={score}" for cid, score in d["retrieved"]))
    print()


def handle_with_notice(orchestrator: Orchestrator, session_id: str, line: str) -> Reply:
    """Print a hint if the answer takes a while (generating on CPU can take about a minute)."""
    timer = threading.Timer(WORKING_NOTICE_DELAY, lambda: print(
        "  ... still working, generating an answer on CPU can take up to a minute", flush=True))
    timer.daemon = True
    timer.start()
    try:
        return orchestrator.handle(session_id, line)
    finally:
        timer.cancel()


def main(argv: list[str] | None = None, orchestrator: Orchestrator | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Parivahan FAQ assistant (CLI)")
    parser.add_argument("--debug", action="store_true", help="show routing and retrieval details")
    parser.add_argument("--session", default=None, help="session id (default: random)")
    args = parser.parse_args(argv)

    try:
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
    except ImportError:
        pass

    directory = index_dir()
    missing = missing_index_files(directory)
    if missing and orchestrator is None:
        print(f"ERROR: search index not found. Missing in {directory}: {', '.join(missing)}", file=sys.stderr)
        print(f"Build it first with:  {REBUILD_COMMAND}", file=sys.stderr)
        return EXIT_INDEX_MISSING

    if orchestrator is None:
        session_dir = Path(os.getenv("SESSION_DIR", DEFAULT_SESSION_DIR))
        orchestrator = Orchestrator(store=SessionStore(session_dir if session_dir.is_absolute()
                                                       else REPO_ROOT / session_dir))
        print("Loading the language model and FAQ index. The first run can take a few minutes...", flush=True)
        try:
            retrieve, _, _ = orchestrator._pipeline()
            retrieve("warm up", k=1, min_score=0.0)  # load the index now, not on the first question
        except Exception as exc:
            print(f"ERROR: could not load the retrieval/answer pipeline: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            return EXIT_PIPELINE_UNAVAILABLE

    session_id = args.session or uuid.uuid4().hex[:8]
    debug = args.debug
    print(f"Parivahan FAQ assistant (session {session_id}). Type /help for commands.")

    while True:
        try:
            line = input("You> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        command = line.strip().lower()
        if command in ("/quit", "/exit"):
            break
        if command == "/help":
            print(HELP_TEXT)
            continue
        if command == "/reset":
            orchestrator.reset(session_id)
            print("Conversation reset.")
            continue
        if command == "/debug":
            debug = not debug
            print(f"Debug output {'on' if debug else 'off'}.")
            continue
        print_reply(handle_with_notice(orchestrator, session_id, line), debug)

    print("Goodbye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
