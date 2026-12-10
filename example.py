"""Example usage of the duck.ai client.

duck.ai needs no auth token.  Set ``DUCKAI_MODEL`` to pick a model, otherwise
the default (``gpt-6-luna``) is used.  Run with::

    python example.py
"""

import os
import sys

from dsk import (
    APIError,
    ChallengeError,
    ChatSession,
    DEFAULT_MODEL,
    DuckAI,
    InputLimitError,
    NetworkError,
    RateLimitError,
    fetch_models,
    list_models,
)


def show_models() -> None:
    """Print duck.ai's live catalog, falling back to the bundled aliases."""
    try:
        entries = fetch_models(timeout=10.0)
    except (NetworkError, APIError) as exc:
        print(f"Live catalog unavailable ({exc}); bundled aliases below.")
        entries = []

    if not entries:
        print(f"Available (bundled): {', '.join(list_models())}")
        return

    print(f"Available ({len(entries)} live models):")
    for entry in entries:
        provider = entry.get("provider") or "duck.ai"
        name = entry.get("name") or entry["id"]
        print(f"  {entry['id']:<24} {provider:<12} {name}")


def show_answer(session: ChatSession, prompt: str) -> None:
    """Ask one question and print the answer as it streams in."""
    print("Response:")
    for chunk in session.chat(prompt):
        if chunk["content"]:
            print(chunk["content"], end="", flush=True)
    print("\n")


def run_chat_example(ai: DuckAI, title: str, prompt: str) -> None:
    print(f"\n{title}")
    print("-" * 80)

    try:
        session = ai.new_chat()
        show_answer(session, prompt)
    except InputLimitError:
        print("[error] Prompt too long: duck.ai caps a single turn at ~16k characters.")
    except RateLimitError as exc:
        print(f"[error] Rate Limit: {exc}")
        if exc.retry_after:
            print(f"Retry after {exc.retry_after:.0f}s.")
    except ChallengeError as exc:
        print(f"[error] Challenge failed: {exc}")
        print("Make sure Node.js >= 18 is on PATH (or set DUCKAI_NODE).")
    except NetworkError as exc:
        print(f"[error] Network: {exc}")
    except APIError as exc:
        print(f"[error] API: {exc}")
        if exc.status_code:
            print(f"Status code: {exc.status_code}")
    except Exception as exc:
        print(f"[error] Unexpected: {exc}")
        print("Please report this issue if it persists.")


def main() -> None:
    model = os.getenv("DUCKAI_MODEL", DEFAULT_MODEL)

    try:
        ai = DuckAI(model=model)
        print(f"Using model: {ai.model}")
        show_models()

        run_chat_example(ai, "Example: simple calculation", "What is 2+2?")
    except KeyboardInterrupt:
        print("\n\nCancelled by user.")
        sys.exit(0)
    except Exception as exc:
        print(f"\n[error] Fatal: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
