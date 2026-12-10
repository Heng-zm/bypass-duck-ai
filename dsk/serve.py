"""OpenAI- and Anthropic-compatible HTTP server for the duck.ai client.

Runs a small local API server backed by duck.ai.  An API key is generated at
startup (or supplied with ``--key`` / ``DUCKAI_API_KEY``) and printed together
with the base URL.

    python -m dsk.serve

Supported protocols:

* OpenAI Chat Completions -- ``POST /v1/chat/completions``
* Anthropic Messages        -- ``POST /v1/messages`` (used by Claude Code)

Both support ``stream: true`` and ``stream: false``.

Endpoints:

    GET  /health
    GET  /v1/models
    POST /v1/chat/completions
    POST /v1/messages
    POST /v1/messages/count_tokens
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from .duck import (
    DEFAULT_MODEL,
    MODELS_TTL,
    DuckAI,
    fold_prompt,
    list_models,
    resolve_model,
)
from .errors import (
    APIError,
    ChallengeError,
    InputLimitError,
    NetworkError,
    RateLimitError,
)

MAX_FOLD_CHARS = 15000
ANTHROPIC_MODEL = "claude-haiku-5-5"


# --------------------------------------------------------------------------- #
# Prompt folding
# --------------------------------------------------------------------------- #


def _text_of(content: Any) -> str:
    """Flatten OpenAI or Anthropic message content to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                kind = part.get("type")
                if kind in (None, "text", "input_text"):
                    text = part.get("text")
                    if isinstance(text, str):
                        parts.append(text)
                elif kind == "tool_result":
                    parts.append(_text_of(part.get("content")))
                elif kind == "tool_use":
                    name = part.get("name") or "tool"
                    payload = part.get("input") or {}
                    parts.append(
                        f"[tool_use {name}] {json.dumps(payload, ensure_ascii=False)}"
                    )
        return "".join(parts)
    return str(content)


def split_messages(
    messages: Any,
) -> tuple[str | None, list[tuple[str, str]], str]:
    """Split a message array into system text, history and the final prompt.

    duck.ai's endpoint is single-turn, so history is rendered as plain text by
    :func:`fold_messages` instead of being sent as separate roles.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")

    system_parts: list[str] = []
    conversation: list[tuple[str, str]] = []

    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        if not isinstance(role, str):
            raise ValueError("each message needs a string role")
        text = _text_of(message.get("content"))

        if role == "system":
            if text:
                system_parts.append(text)
        elif role in ("user", "assistant"):
            conversation.append((role.capitalize(), text))

    if not conversation:
        raise ValueError("messages must include a user message")

    history = conversation[:-1]
    prompt = conversation[-1][1]
    return ("\n\n".join(system_parts) or None), history, prompt


def fold_messages(messages: Any, max_chars: int = MAX_FOLD_CHARS) -> str:
    """Render an OpenAI ``messages`` array as one duck.ai prompt.

    duck.ai caps a turn at roughly 16k characters, while agent clients such as
    Claude Code send system prompts larger than that, so the system block is
    truncated as a last resort (the user prompt is preserved where possible).
    """
    system, history, prompt = split_messages(messages)
    return fold_prompt(system, history, prompt, max_chars)


def anthropic_prompt(payload: dict[str, Any]) -> str:
    """Build a duck.ai prompt from an Anthropic Messages request body.

    Claude Code sends its environment context as a trailing message with
    ``role: "system"`` inside ``messages`` (in addition to the top-level
    ``system`` field), so inline system messages are folded into the system
    prompt instead of being rejected.
    """
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")

    system_parts: list[str] = []
    system = _text_of(payload.get("system"))
    if system:
        system_parts.append(system)

    converted: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        if role == "system":
            text = _text_of(message.get("content"))
            if text:
                system_parts.append(text)
            continue
        if role not in ("user", "assistant"):
            raise ValueError(f"unsupported message role: {role!r}")
        converted.append({"role": role, "content": message.get("content")})

    if not converted:
        raise ValueError("messages must include a user message")

    if system_parts:
        converted.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})

    return fold_messages(converted)


def count_tokens(text: str) -> int:
    """Rough token estimate (duck.ai does not report real usage)."""
    return max(1, len(text) // 4)


_MODEL_FAMILIES = (
    # Specific families first so, e.g., "gpt-5-mini" does not fall into "gpt".
    ("sonnet", "claude-sonnet-5-5"),
    ("opus", "claude-opus-5-5"),
    ("haiku", "claude-haiku-5-5"),
    ("terra", "gpt-6.1-terra"),
    ("sol", "gpt-6.2-sol"),
    ("luna", "gpt-6-luna"),
    ("mini", "gpt-5.4-mini"),
    ("nano", "gpt-5.4-mini"),
    ("mistral", "mistral-small-2603"),
    ("gemma", "tinfoil/gemma4-31b"),
    ("oss", "tinfoil/gpt-oss-120b"),
    ("llama", "tinfoil/gpt-oss-120b"),
    ("gpt", "gpt-6-luna"),
    ("o1", "gpt-6-luna"),
    ("o3", "gpt-6-luna"),
    ("claude", "claude-haiku-5-5"),
)


def resolve_request_model(
    name: Any,
    default: str,
    known: set | None = None,
) -> str:
    """Map a client model id (often a Claude/OpenAI alias) to a duck.ai id.

    ``known`` is the set of ids the upstream currently advertises; when it is
    omitted the bundled static list is used.
    """
    if not name:
        return default
    resolved = resolve_model(name)
    if known is None:
        known_ids = set(list_models())
    elif isinstance(known, (set, frozenset)):
        known_ids = known
    else:
        known_ids = set(known)
    if resolved in known_ids:
        return resolved

    lowered = str(name).lower()
    for needle, target in _MODEL_FAMILIES:
        if needle in lowered and target in known_ids:
            return target
    return resolved


# --------------------------------------------------------------------------- #
# HTTP handler
# --------------------------------------------------------------------------- #


class DuckAIRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: DuckAIServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        print(f"[duck.ai] {self.address_string()} - {format % args}", flush=True)

    # ------------------------------------------------------------------ util

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(
        self,
        status: int,
        message: str,
        type_: str = "invalid_request_error",
        code: str | None = None,
    ) -> None:
        self._send_json(
            status,
            {"error": {"message": message, "type": type_, "code": code}},
        )

    def _anthropic_error(
        self,
        status: int,
        message: str,
        type_: str = "invalid_request_error",
    ) -> None:
        self._send_json(
            status,
            {"type": "error", "error": {"type": type_, "message": message}},
        )

    def _authorized(self) -> bool:
        expected = self.server.api_key
        if not expected:
            return True

        token = ""
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
        if not token:
            token = (self.headers.get("x-api-key") or "").strip()
        return bool(token) and hmac.compare_digest(token, expected)

    def _require_auth(self, anthropic: bool = False) -> bool:
        if self._authorized():
            return True
        message = "Missing or invalid API key."
        if anthropic:
            self._anthropic_error(401, message, "authentication_error")
        else:
            self._error(401, message, "authentication_error", "invalid_api_key")
        return False

    def _read_body(self) -> bytes | None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._error(400, "Invalid Content-Length header")
            self.close_connection = True
            return None
        return self.rfile.read(length) if length else b""

    def _write_chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def _sse(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        self._write_chunk(b"data: " + data + b"\n\n")

    def _sse_event(self, event: str, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        self._write_chunk(
            b"event: " + event.encode("ascii") + b"\ndata: " + data + b"\n\n"
        )

    def _start_stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _end_chunks(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self.close_connection = True

    # ------------------------------------------------------------------ routes

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Allow", "GET, POST, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta",
        )
        self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path.rstrip("/") or "/"
        status = 200 if path in ("/", "/v1", "/health", "/v1/models") else 404
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path.rstrip("/") or "/"

        if path == "/health":
            self._send_json(200, {"status": "ok"})
            return

        if path in ("/", "/v1"):
            self._send_json(
                200,
                {
                    "service": "duck.ai",
                    "health": "/health",
                    "models": "/v1/models",
                    "openai": "/v1/chat/completions",
                    "anthropic": "/v1/messages",
                },
            )
            return

        if path in ("/v1/models", "/models"):
            if not self._require_auth():
                return
            entries = self.server.model_entries()
            ids = [entry["id"] for entry in entries]
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": entry["id"],
                            "object": "model",
                            "type": "model",
                            "display_name": entry.get("name") or entry["id"],
                            "provider": entry.get("provider") or "duck.ai",
                            "created": 0,
                            "created_at": "1970-01-01T00:00:00Z",
                            "owned_by": entry.get("provider") or "duck.ai",
                        }
                        for entry in entries
                    ],
                    "has_more": False,
                    "first_id": ids[0] if ids else None,
                    "last_id": ids[-1] if ids else None,
                },
            )
            return

        self._error(404, f"Unknown path: {self.path}", "not_found_error", "not_found")

    def do_POST(self) -> None:  # noqa: N802
        # Read the body first so a rejected request does not desynchronise a
        # keep-alive connection.
        raw = self._read_body()
        if raw is None:
            return

        path = urlsplit(self.path).path.rstrip("/")
        anthropic_route = path in ("/v1/messages", "/messages")

        if path in (
            "/v1/messages/count_tokens",
            "/messages/count_tokens",
        ):
            if not self._require_auth(anthropic=True):
                return
            self._handle_count_tokens(raw)
            return

        if anthropic_route:
            if not self._require_auth(anthropic=True):
                return
            self._handle_anthropic(raw)
            return

        if path in ("/v1/chat/completions", "/chat/completions"):
            if not self._require_auth():
                return
            self._handle_openai(raw)
            return

        self._error(404, f"Unknown path: {self.path}", "not_found_error", "not_found")

    # ----------------------------------------------------------------- parsing

    @staticmethod
    def _parse(raw: bytes) -> dict[str, Any] | None:
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    def _parse_or_error(self, raw: bytes, anthropic: bool) -> dict[str, Any] | None:
        payload = self._parse(raw)
        if payload is None:
            message = "Request body must be a JSON object"
            if anthropic:
                self._anthropic_error(400, message)
            else:
                self._error(400, message)
        return payload

    # ------------------------------------------------------------ OpenAI path

    def _handle_openai(self, raw: bytes) -> None:
        payload = self._parse_or_error(raw, anthropic=False)
        if payload is None:
            return

        try:
            prompt = fold_messages(payload.get("messages"))
        except ValueError as exc:
            self._error(400, str(exc))
            return

        requested = payload.get("model")
        default_model = self.server.model or DEFAULT_MODEL
        if requested:
            model = resolve_request_model(
                requested, default_model, known=self.server.known_ids()
            )
        else:
            model = default_model
        completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        if payload.get("stream"):
            self._openai_stream(completion_id, created, model, prompt)
        else:
            self._openai_json(completion_id, created, model, prompt)

    def _openai_json(
        self, completion_id: str, created: int, model: str, prompt: str
    ) -> None:
        try:
            answer = "".join(
                chunk["content"]
                for chunk in self.server.client.chat(prompt, model)
                if chunk.get("type") == "text" and chunk.get("content")
            )
        except Exception as exc:  # noqa: BLE001 - mapped to an HTTP error below
            self._upstream_error(exc)
            return

        prompt_tokens = count_tokens(prompt)
        completion_tokens = count_tokens(answer)
        self._send_json(
            200,
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
        )

    def _openai_stream(
        self, completion_id: str, created: int, model: str, prompt: str
    ) -> None:
        self._start_stream()

        def event(delta: dict[str, Any], finish: str | None) -> None:
            self._sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
            )

        try:
            event({"role": "assistant", "content": ""}, None)
            for chunk in self.server.client.chat(prompt, model):
                text = chunk.get("content") or ""
                if text:
                    event({"content": text}, None)
            event({}, "stop")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            return
        except Exception as exc:  # noqa: BLE001 - headers are already sent
            self._sse(
                {
                    "error": {
                        "message": str(exc),
                        "type": "upstream_error",
                        "code": type(exc).__name__,
                    }
                }
            )

        try:
            self._write_chunk(b"data: [DONE]\n\n")
            self._end_chunks()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    # --------------------------------------------------------- Anthropic path

    def _handle_anthropic(self, raw: bytes) -> None:
        payload = self._parse_or_error(raw, anthropic=True)
        if payload is None:
            return

        try:
            prompt = anthropic_prompt(payload)
        except ValueError as exc:
            self._anthropic_error(400, str(exc))
            return

        known = self.server.known_ids()
        default = ANTHROPIC_MODEL if ANTHROPIC_MODEL in known else self.server.model
        model = resolve_request_model(payload.get("model"), default, known=known)
        message_id = "msg_" + uuid.uuid4().hex[:24]

        if payload.get("stream"):
            self._anthropic_stream(message_id, model, prompt)
        else:
            self._anthropic_json(message_id, model, prompt)

    def _anthropic_json(self, message_id: str, model: str, prompt: str) -> None:
        try:
            answer = "".join(
                chunk["content"]
                for chunk in self.server.client.chat(prompt, model)
                if chunk.get("type") == "text" and chunk.get("content")
            )
        except Exception as exc:  # noqa: BLE001 - mapped to an HTTP error below
            self._upstream_error(exc, anthropic=True)
            return

        self._send_json(
            200,
            {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": answer}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": count_tokens(prompt),
                    "output_tokens": count_tokens(answer),
                },
            },
        )

    def _anthropic_stream(self, message_id: str, model: str, prompt: str) -> None:
        self._start_stream()
        output_chars = 0

        try:
            self._sse_event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": count_tokens(prompt),
                            "output_tokens": 0,
                        },
                    },
                },
            )
            self._sse_event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            )
            self._sse_event("ping", {"type": "ping"})

            for chunk in self.server.client.chat(prompt, model):
                text = chunk.get("content") or ""
                if not text:
                    continue
                output_chars += len(text)
                self._sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": text},
                    },
                )

            self._sse_event(
                "content_block_stop",
                {"type": "content_block_stop", "index": 0},
            )
            self._sse_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": max(1, output_chars // 4)},
                },
            )
            self._sse_event("message_stop", {"type": "message_stop"})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            return
        except Exception as exc:  # noqa: BLE001 - headers are already sent
            self._sse_event(
                "error",
                {
                    "type": "error",
                    "error": {"type": "api_error", "message": str(exc)},
                },
            )

        try:
            self._end_chunks()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _handle_count_tokens(self, raw: bytes) -> None:
        payload = self._parse_or_error(raw, anthropic=True)
        if payload is None:
            return

        try:
            prompt = anthropic_prompt(payload)
        except ValueError as exc:
            self._anthropic_error(400, str(exc))
            return

        self._send_json(200, {"input_tokens": count_tokens(prompt)})

    # -------------------------------------------------------------- errors

    def _upstream_error(self, exc: Exception, anthropic: bool = False) -> None:
        status = 502
        type_ = "api_error"
        if isinstance(exc, InputLimitError):
            status, type_ = 400, "invalid_request_error"
        elif isinstance(exc, RateLimitError):
            status, type_ = 429, "rate_limit_error"
        elif isinstance(exc, NetworkError):
            status, type_ = 503, "api_error"
        elif isinstance(exc, ChallengeError):
            status, type_ = 502, "api_error"
        elif (
            isinstance(exc, APIError)
            and exc.status_code
            and 400 <= exc.status_code < 600
        ):
            status, type_ = exc.status_code, "api_error"

        if anthropic:
            self._anthropic_error(status, str(exc), type_)
        else:
            self._error(status, str(exc), "upstream_error", type(exc).__name__)


# --------------------------------------------------------------------------- #
# Server
# --------------------------------------------------------------------------- #


class DuckAIServer(ThreadingHTTPServer):
    """``ThreadingHTTPServer`` that carries the shared duck.ai client and key.

    Threading only keeps an idle keep-alive connection from blocking the
    listener; the duck.ai client itself serialises upstream requests.
    """

    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        client: DuckAI,
        api_key: str,
        model: str = DEFAULT_MODEL,
    ) -> None:
        super().__init__(address, DuckAIRequestHandler)
        self.client = client
        self.api_key = api_key
        self.model = resolve_model(model)
        self._models_lock = threading.Lock()
        self._model_entries: list[dict[str, Any]] | None = None
        self._model_ids: list[str] | None = None
        self._model_id_set: set | None = None
        self._models_at = 0.0

    def _load_model_entries(self) -> list[dict[str, Any]]:
        get_models = getattr(self.client, "models", None)
        if callable(get_models):
            try:
                entries = get_models()
            except Exception:  # noqa: BLE001 - listing must not fail the server
                entries = []
            entries = [
                entry
                for entry in entries or []
                if isinstance(entry, dict) and entry.get("id")
            ]
            if entries:
                return entries
        return [
            {"id": model, "provider": "duck.ai", "name": model}
            for model in list_models()
        ]

    def model_entries(self, force: bool = False) -> list[dict[str, Any]]:
        """Return the live model catalog, with the static aliases as fallback."""
        now = time.monotonic()
        with self._models_lock:
            cached = self._model_entries
            if (
                not force
                and cached is not None
                and (now - self._models_at) < MODELS_TTL
            ):
                return cached

        entries = self._load_model_entries()
        ids = [entry["id"] for entry in entries]
        with self._models_lock:
            self._model_entries = entries
            self._model_ids = ids
            self._model_id_set = set(ids)
            self._models_at = time.monotonic()
        return entries

    def model_ids(self) -> list[str]:
        """Return the ids of the live model catalog."""
        self.model_entries()
        with self._models_lock:
            return list(self._model_ids or [])

    def known_ids(self) -> set:
        """Return the live model ids as a set, for request alias resolution."""
        self.model_entries()
        with self._models_lock:
            return self._model_id_set or set()

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Ignore clients that hang up mid-request (common with CLI probes)."""
        exc = sys.exc_info()[1]
        if isinstance(
            exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)
        ):
            return
        super().handle_error(request, client_address)


def generate_key() -> str:
    """Create a new API key in the usual ``sk-...`` shape."""
    return "sk-duck-" + secrets.token_urlsafe(32)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    client: DuckAI | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    min_interval: float = 30.0,
    max_retries: int = 3,
) -> DuckAIServer:
    """Build (but do not start) a duck.ai API server.

    Pass ``api_key=""`` to disable authentication.  ``api_key=None`` generates
    a fresh key.
    """
    resolved_model = resolve_model(model)
    if client is None:
        client = DuckAI(
            model=resolved_model,
            min_interval=min_interval,
            max_retries=max_retries,
        )
    key = generate_key() if api_key is None else api_key
    return DuckAIServer((host, port), client, key, resolved_model)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve duck.ai as an OpenAI- and Anthropic-compatible API."
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)"
    )
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Default model (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--key",
        default=os.environ.get("DUCKAI_API_KEY"),
        help="API key to require (default: DUCKAI_API_KEY or a generated key)",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Do not require an API key (only safe on localhost)",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=30.0,
        help="Minimum seconds between duck.ai requests (default: 30)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Retries per request when duck.ai throttles (default: 3)",
    )
    args = parser.parse_args(argv)

    api_key = "" if args.no_auth else args.key
    server = create_server(
        args.host,
        args.port,
        api_key=api_key,
        model=args.model,
        min_interval=args.min_interval,
        max_retries=args.max_retries,
    )
    host, port = server.server_address[:2]
    display_key = server.api_key or "(authentication disabled)"

    print("duck.ai API server", flush=True)
    print(f"  Base URL:   http://{host}:{port}/v1", flush=True)
    print(f"  API key:    {display_key}", flush=True)
    print(f"  Model:      {server.model}", flush=True)
    print("  OpenAI:     /v1/chat/completions", flush=True)
    print("  Anthropic:  /v1/messages", flush=True)
    print("  Header:     Authorization: Bearer <key>  (or x-api-key)", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.", flush=True)
    finally:
        server.server_close()
        server.client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
