"""Command-line chat client for duck.ai.

Two modes:

* direct -- talk to duck.ai through the bundled client::

      python -m dsk.cli "What is 2+2?"

* server -- talk to a running ``python -m dsk.serve`` instance::

      python -m dsk.cli --url http://127.0.0.1:8000/v1 --key sk-duck-... "Hi"

With no prompt it starts a small interactive loop (``exit`` or Ctrl+C quits).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator

import requests

from .duck import DEFAULT_MODEL, DuckAI, fetch_models


def stream_direct(prompt: str, *, session) -> Iterator[str]:
    for chunk in session.chat(prompt):
        if chunk.get("content"):
            yield chunk["content"]


def stream_server(
    *,
    url: str,
    key: str,
    model: str,
    messages: list[dict],
    timeout: float = 180.0,
) -> Iterator[str]:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    body = {"model": model, "messages": messages, "stream": True}
    with requests.post(
        url.rstrip("/") + "/chat/completions",
        headers=headers,
        json=body,
        stream=True,
        timeout=timeout,
    ) as response:
        if response.status_code >= 400:
            try:
                detail = response.json()["error"]["message"]
            except Exception:
                detail = response.text[:300]
            raise RuntimeError(f"HTTP {response.status_code}: {detail}")

        for raw in response.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            if "error" in event:
                raise RuntimeError(event["error"].get("message", "upstream error"))
            for choice in event.get("choices") or []:
                text = (choice.get("delta") or {}).get("content")
                if text:
                    yield text


def ask_once(args: argparse.Namespace, prompt: str, session=None, messages=None) -> str:
    parts: list[str] = []
    if args.url:
        assert messages is not None
        messages.append({"role": "user", "content": prompt})
        stream = stream_server(
            url=args.url,
            key=args.key,
            model=args.model,
            messages=messages,
        )
    else:
        assert session is not None
        stream = stream_direct(prompt, session=session)

    try:
        for text in stream:
            print(text, end="", flush=True)
            parts.append(text)
    finally:
        print(flush=True)

    answer = "".join(parts)
    if messages is not None:
        messages.append({"role": "assistant", "content": answer})
    return answer


def fetch_server_models(url: str, key: str, timeout: float = 30.0) -> list[dict]:
    headers = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    with requests.get(
        url.rstrip("/") + "/models", headers=headers, timeout=timeout
    ) as response:
        if response.status_code >= 400:
            try:
                detail = response.json()["error"]["message"]
            except Exception:
                detail = response.text[:300]
            raise RuntimeError(f"HTTP {response.status_code}: {detail}")
        data = response.json()
    return data.get("data") or []


def print_models(entries: list[dict]) -> None:
    if not entries:
        print("No models reported.", flush=True)
        return

    rows = [
        (
            str(entry.get("id") or ""),
            str(entry.get("provider") or entry.get("owned_by") or ""),
            str(entry.get("name") or entry.get("display_name") or ""),
        )
        for entry in entries
    ]
    id_width = max(len("ID"), *(len(row[0]) for row in rows))
    provider_width = max(len("PROVIDER"), *(len(row[1]) for row in rows))
    print(f"{'ID':<{id_width}}  {'PROVIDER':<{provider_width}}  NAME", flush=True)
    for model_id, provider, name in rows:
        print(
            f"{model_id:<{id_width}}  {provider:<{provider_width}}  {name}", flush=True
        )


def run_models(args: argparse.Namespace) -> int:
    if args.url:
        print_models(fetch_server_models(args.url, args.key))
    else:
        print_models(fetch_models(timeout=30.0))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chat with duck.ai from the terminal.")
    parser.add_argument(
        "prompt", nargs="*", help="Question to ask (omit for interactive mode)"
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("DUCKAI_MODEL", DEFAULT_MODEL),
        help=f"Model id or alias (default: {DEFAULT_MODEL})",
    )
    parser.add_argument("--system", default=None, help="Optional system instructions")
    parser.add_argument(
        "--url",
        default=os.environ.get("OPENAI_BASE_URL"),
        help="Use a running API server instead of duck.ai directly (e.g. http://127.0.0.1:8000/v1)",
    )
    parser.add_argument(
        "--key",
        default=os.environ.get("OPENAI_API_KEY", ""),
        help="API key for --url (default: OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--models",
        action="store_true",
        help="List the models available from duck.ai and exit",
    )
    args = parser.parse_args(argv)

    if args.models:
        try:
            return run_models(args)
        except Exception as exc:  # noqa: BLE001 - CLI boundary
            print(f"[error] {exc}", file=sys.stderr, flush=True)
            return 1

    prompt = " ".join(args.prompt).strip()
    session = None
    messages: list[dict] | None = None

    if args.url:
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
    else:
        client = DuckAI(model=args.model)
        session = client.new_chat(system=args.system, model=args.model)

    try:
        if prompt:
            ask_once(args, prompt, session=session, messages=messages)
            return 0

        print("Interactive mode. Type 'exit' or press Ctrl+C to quit.", flush=True)
        while True:
            try:
                prompt = input("you> ").strip()
            except EOFError:
                print(flush=True)
                break
            if not prompt:
                continue
            if prompt.lower() in ("exit", "quit", "q"):
                break
            ask_once(args, prompt, session=session, messages=messages)
    except KeyboardInterrupt:
        print("\nCancelled.", flush=True)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"\n[error] {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if session is not None:
            session.client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
