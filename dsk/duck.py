"""A small client for DuckDuckGo's AI chat (https://duck.ai).

duck.ai needs no account or token: access is anonymous. What it does need is
the ``x-vqd-hash-1`` anti-bot proof, which is a JS challenge that has to be
executed (see ``dsk.challenge``). There is no browser required.

The upstream API is undocumented and single-turn: it accepts one ``user``
message, refuses ``system``/``assistant`` roles, and caps the prompt at roughly
16k characters. ``ChatSession`` keeps history client-side and folds it into that
single turn, which is what the web UI does too.
"""

from __future__ import annotations

import base64
import codecs
import hashlib
import json
import random
import re
import threading
import time
import uuid
from collections.abc import Generator
from typing import Any

import requests

from .challenge import solve as solve_challenge
from .errors import (
    APIError,
    ChallengeError,
    DuckAIError,
    InputLimitError,
    NetworkError,
    RateLimitError,
)

__all__ = [
    "DuckAI",
    "ChatSession",
    "MODELS",
    "DEFAULT_MODEL",
    "DEFAULT_USER_AGENT",
    "DuckAIError",
    "NetworkError",
    "ChallengeError",
    "RateLimitError",
    "InputLimitError",
    "APIError",
    "list_models",
    "fetch_models",
    "resolve_model",
]

BASE_URL = "https://duck.ai"
STATUS_PATH = "/duckchat/v1/status"
CHAT_PATH = "/duckchat/v1/chat"
MODELS_PATH = "/duckchat/v1/models"

# A recent desktop Chrome is required: DuckDuckGo's fraud score rejects older
# version strings with 418 ERR_CHALLENGE (overrideCode d78d), so keep this fresh
# or pass your own ``user_agent``.
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/149.0.0.0 Safari/537.36"
)

DEFAULT_MODEL = "gpt-6-luna"
MAX_PROMPT_CHARS = 16000

#: Friendly aliases -> upstream model ids. Anything not listed is passed through
#: unchanged, so new ids work as soon as DuckDuckGo ships them.
MODELS: dict[str, str] = {
    "luna": "gpt-6-luna",
    "gpt-6-luna": "gpt-6-luna",
    "gpt-5.6-luna": "gpt-6-luna",
    "terra": "gpt-6.1-terra",
    "gpt-6.1-terra": "gpt-6.1-terra",
    "sol": "gpt-6.2-sol",
    "gpt-6.2-sol": "gpt-6.2-sol",
    "mini": "gpt-5.4-mini",
    "gpt-5.4-mini": "gpt-5.4-mini",
    "nano": "gpt-5.4-mini",
    "gpt-5.4-nano": "gpt-5.4-mini",
    "haiku": "claude-haiku-5-5",
    "claude-haiku": "claude-haiku-5-5",
    "claude-haiku-5-5": "claude-haiku-5-5",
    "claude-haiku-4-5": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5",
    "claude-sonnet": "claude-sonnet-5-5",
    "claude-sonnet-5-5": "claude-sonnet-5-5",
    "claude-sonnet-4-5": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
    "claude-opus": "claude-opus-5-5",
    "claude-opus-5-5": "claude-opus-5-5",
    "claude-opus-5": "claude-opus-5-5",
    "mistral": "mistral-small-2603",
    "mistral-small": "mistral-small-2603",
    "mistral-small-2603": "mistral-small-2603",
    "gpt-oss": "tinfoil/gpt-oss-120b",
    "gpt-oss-120b": "tinfoil/gpt-oss-120b",
    "oss": "tinfoil/gpt-oss-120b",
    "tinfoil/gpt-oss-120b": "tinfoil/gpt-oss-120b",
    "gemma": "tinfoil/gemma4-31b",
    "gemma4": "tinfoil/gemma4-31b",
    "tinfoil/gemma4-31b": "tinfoil/gemma4-31b",
}

#: How long a fresh client waits between requests. A rejected request extends
#: DuckDuckGo's fraud-score cooldown, so retrying quickly makes it worse. On an
#: unauthenticated IP the observed floor is ~25-30s; lower it only if you know
#: your IP is not already scored.
DEFAULT_MIN_INTERVAL = 30.0

#: Seconds to wait before retry n (0-based), for 418/429/network failures.
#: Keep this short on purpose: every rejected POST extends the cooldown, so
#: past a couple of attempts it is better to surface the error than to hammer.
RETRY_SCHEDULE = (30, 60)

#: How long :meth:`DuckAI.models` keeps a fetched catalog before refreshing it.
MODELS_TTL = 300.0

_FE_VERSION_RE = re.compile(r"serp_\d{8}_\d{6}_[A-Z]{2}-[0-9a-f]{20,40}")
_TAG_RE = re.compile(r'data-version-tag="([^"]*)"')
_SHA_RE = re.compile(r'data-version-sha="([^"]*)"')

#: Sentinel returned by the SSE line parser when the server sends ``[DONE]``.
_DONE = object()


def resolve_model(name: str) -> str:
    """Map a friendly alias (``"haiku"``) to an upstream model id."""
    if not name:
        return DEFAULT_MODEL
    key = str(name).strip()
    return MODELS.get(key.lower(), key)


def list_models() -> list[str]:
    """Return the upstream model ids this client knows about."""
    return sorted(set(MODELS.values()))


def _static_model_entries() -> list[dict[str, Any]]:
    """Build catalog entries from the bundled ``MODELS`` aliases."""
    return [
        {"id": model, "provider": "duck.ai", "name": model} for model in list_models()
    ]


def fetch_models(
    session: requests.Session | None = None,
    timeout: float = 30.0,
    user_agent: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch the live model catalog from duck.ai.

    Returns the upstream model objects (each has at least an ``id``, and
    usually ``provider`` and ``name``). Unlike chatting, this endpoint needs no
    anti-bot challenge.

    Raises :class:`NetworkError` if the request cannot be made and
    :class:`APIError` for a non-200 or malformed response.
    """
    own_session = session is None
    sess = session or requests.Session()
    headers = {
        "Accept": "application/json",
        "Accept-Language": "en-US,en;q=0.9",
        "User-Agent": user_agent or DEFAULT_USER_AGENT,
    }
    try:
        resp = sess.get(BASE_URL + MODELS_PATH, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        raise NetworkError(f"Could not fetch the duck.ai model list: {exc}") from exc
    finally:
        if own_session:
            sess.close()

    if resp.status_code != 200:
        raise APIError(
            f"Model list endpoint returned HTTP {resp.status_code}: {resp.text[:200]}",
            resp.status_code,
        )

    try:
        data = resp.json()
    except ValueError as exc:
        raise APIError(f"Model list was not valid JSON: {exc}") from exc

    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        raise APIError("Model list response did not contain a 'models' array")

    entries: list[dict[str, Any]] = []
    for entry in models:
        if isinstance(entry, dict):
            model_id = entry.get("id")
            if isinstance(model_id, str) and model_id.strip():
                entries.append(entry)
    return entries


#: Markers appended when a prompt has to be shortened.
SYSTEM_TRUNCATED_MARKER = "\n...[system prompt truncated]"
TRUNCATED_MARKER = "\n...[truncated]"


def fold_prompt(
    system: str | None,
    history: list[tuple[str, str]],
    prompt: str,
    max_chars: int,
) -> str:
    """Render system text, history and a prompt as one duck.ai turn.

    duck.ai accepts a single ``user`` message. History pairs are dropped from
    the oldest end first; if the result is still too large the system block is
    trimmed, and only as a last resort the prompt itself. The user's prompt is
    preserved whenever it fits on its own.
    """

    def render() -> str:
        parts: list[str] = []
        if system:
            parts.append(f"System instructions:\n{system}")
        if history:
            lines = ["Conversation so far:"]
            lines.extend(f"{role}: {text}" for role, text in history)
            parts.append("\n".join(lines))
        parts.append(prompt)
        return "\n\n".join(parts)

    text = render()
    # Drop the oldest exchanges (pairs stay together) until it fits.
    while len(text) > max_chars and len(history) >= 2:
        history = history[2:]
        text = render()

    # Still too large: trim the system prompt, keeping its beginning.
    if len(text) > max_chars and system:
        marker = SYSTEM_TRUNCATED_MARKER
        overhead = len(text) - len(system)
        keep = max_chars - overhead - len(marker)
        system = system[:keep].rstrip() + marker if keep > 0 else ""
        text = render()

    # Last resort: drop the system block, then trim the prompt itself.
    if len(text) > max_chars:
        system = ""
        text = render()
        marker = TRUNCATED_MARKER
        overhead = len(text) - len(prompt)
        keep = max_chars - overhead - len(marker)
        prompt = prompt[:keep].rstrip() + marker if keep > 0 else ""
        text = render()

    return text


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64_json(obj: Any) -> str:
    return _b64(json.dumps(obj, separators=(",", ":")).encode("utf-8"))


def _sha256_b64(text: str) -> str:
    return _b64(hashlib.sha256(text.encode("utf-8")).digest())


class DuckAI:
    """Client for the duck.ai chat endpoint.

    >>> ai = DuckAI()
    >>> print(ai.ask("Explain unit tests in one sentence."))
    'A unit test checks one small piece of code in isolation.'

    Every request is serialised and spaced by ``min_interval`` seconds because
    the upstream fraud score throttles bursts.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        user_agent: str | None = None,
        timeout: float = 60.0,
        min_interval: float = DEFAULT_MIN_INTERVAL,
        max_retries: int = 3,
        session: requests.Session | None = None,
    ) -> None:
        self.model = resolve_model(model)
        self.user_agent = user_agent or DEFAULT_USER_AGENT
        self.timeout = timeout
        self.min_interval = max(0.0, float(min_interval))
        self.max_retries = max(1, int(max_retries))

        self._session = session or requests.Session()
        self._session.headers.update(
            {
                "User-Agent": self.user_agent,
                "Accept-Language": "en-US,en;q=0.9",
            }
        )

        self._fe_version = ""
        self._lock = threading.Lock()
        self._last_request = 0.0

        self._models_cache: list[dict[str, Any]] | None = None
        self._models_at = 0.0
        self._models_lock = threading.Lock()
        self._models_fetch_lock = threading.Lock()

    # ------------------------------------------------------------------ setup

    def __enter__(self) -> DuckAI:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._session.close()
        except Exception:
            pass

    @staticmethod
    def list_models() -> list[str]:
        """Return the upstream model ids this client knows about."""
        return list_models()

    def models(self, force: bool = False) -> list[dict[str, Any]]:
        """Return the live duck.ai model catalog.

        The catalog is cached for :data:`MODELS_TTL` seconds. If a refresh
        fails, the previous catalog is reused; if there is none, the bundled
        ``MODELS`` aliases are returned so callers always get a usable list.

        Concurrent refreshes are coalesced so a burst of requests performs at
        most one network call, and the lock is not held during that call.
        """
        now = time.monotonic()
        with self._models_lock:
            cached = self._models_cache
            if (
                not force
                and cached is not None
                and (now - self._models_at) < MODELS_TTL
            ):
                return list(cached)

        with self._models_fetch_lock:
            # Another thread may have refreshed while this one waited.
            now = time.monotonic()
            with self._models_lock:
                cached = self._models_cache
                if (
                    not force
                    and cached is not None
                    and (now - self._models_at) < MODELS_TTL
                ):
                    return list(cached)

            try:
                fetched = fetch_models(
                    session=self._session,
                    timeout=self.timeout,
                    user_agent=self.user_agent,
                )
            except (NetworkError, APIError):
                with self._models_lock:
                    cached = self._models_cache
                if cached is not None:
                    return list(cached)
                return _static_model_entries()

            with self._models_lock:
                self._models_cache = fetched
                self._models_at = now
            return list(fetched)

    def model_ids(self, force: bool = False) -> list[str]:
        """Return the ids of the live model catalog (static fallback)."""
        return [entry["id"] for entry in self.models(force=force)]

    @property
    def fe_version(self) -> str:
        """Frontend build token scraped from the homepage (empty until first use)."""
        return self._fe_version

    def _ensure_version(self) -> None:
        """Read ``data-version-tag`` / ``data-version-sha`` once to build ``x-fe-version``."""
        if self._fe_version:
            return
        try:
            resp = self._session.get(BASE_URL + "/", timeout=self.timeout)
            resp.raise_for_status()
            body = resp.text
        except requests.RequestException:
            # The header is optional; the challenge is what actually gates us.
            self._fe_version = ""
            return

        match = _FE_VERSION_RE.search(body)
        if match:
            self._fe_version = match.group(0)
            return

        tag = _TAG_RE.search(body)
        sha = _SHA_RE.search(body)
        self._fe_version = (
            f"{tag.group(1) if tag else 'dev'}-{sha.group(1) if sha else 'hash'}"
        )

    def refresh_version(self) -> None:
        """Force a re-read of the frontend build token (call after a 400/418 streak)."""
        self._fe_version = ""
        self._ensure_version()

    # -------------------------------------------------------------- challenge

    def _headers(self, **extra: str) -> dict[str, str]:
        headers = {
            "Origin": BASE_URL,
            "Referer": BASE_URL + "/",
            "sec-ch-ua": '"Google Chrome";v="149", "Chromium";v="149", "Not)A;Brand";v="24"',
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"Windows"',
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "cors",
            "sec-fetch-site": "same-origin",
        }
        if self._fe_version:
            headers["x-fe-version"] = self._fe_version
        headers.update(extra)
        return headers

    def _fetch_challenge(self) -> str:
        """GET ``/status`` and return the decoded challenge source."""
        try:
            resp = self._session.get(
                BASE_URL + STATUS_PATH,
                headers=self._headers(
                    **{
                        "Accept": "*/*",
                        "x-vqd-accept": "1",
                        "Cache-Control": "no-store",
                        "Pragma": "no-cache",
                    }
                ),
                params={"request": f"{int(time.time() * 1000):x}{id(self):x}"},
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise NetworkError(f"Could not fetch the duck.ai challenge: {exc}") from exc

        if resp.status_code != 200:
            raise APIError(
                f"Challenge endpoint returned HTTP {resp.status_code}: {resp.text[:200]}",
                resp.status_code,
            )

        raw = resp.headers.get("x-vqd-hash-1")
        if not raw:
            raise ChallengeError("Server did not return an x-vqd-hash-1 challenge")

        try:
            return base64.b64decode(raw + "=" * (-len(raw) % 4)).decode(
                "utf-8", "replace"
            )
        except Exception as exc:  # pragma: no cover - malformed header
            raise ChallengeError(
                f"Challenge header was not valid base64: {exc}"
            ) from exc

    def _build_proof(self, solved: dict[str, Any]) -> str:
        """Turn a solved challenge into the ``x-vqd-hash-1`` header value."""
        try:
            proof = {
                "server_hashes": solved["server_hashes"],
                "client_hashes": [
                    _sha256_b64(value) for value in solved["client_hashes"]
                ],
                "signals": solved.get("signals") or {},
                "meta": {
                    **solved["meta"],
                    "origin": BASE_URL,
                    "duration": "58",
                    "stack": (
                        "Error\n"
                        "    at l (https://duck.ai/dist/duckai-dist/entry.duckai.js:2:2129171)\n"
                        "    at async https://duck.ai/dist/duckai-dist/entry.duckai.js:2:1859809"
                    ),
                },
            }
        except (KeyError, TypeError) as exc:
            raise ChallengeError(f"Malformed challenge result: {exc}") from exc
        return _b64_json(proof)

    def _fe_signals(self) -> str:
        now_ms = int(time.time() * 1000)
        events = []
        elapsed = random.randint(80, 180)
        events.append({"name": "onboarding_impression_1", "delta": elapsed})
        elapsed += random.randint(120, 260)
        events.append({"name": "onboarding_impression_2", "delta": elapsed})
        elapsed += random.randint(200, 500)
        events.append({"name": "startNewChat", "delta": elapsed})
        for _ in range(random.randint(6, 18)):
            elapsed += random.randint(40, 180)
            events.append({"name": "user_input", "delta": elapsed})
        elapsed += random.randint(120, 350)
        events.append({"name": "user_submit", "delta": elapsed})
        return _b64_json(
            {
                "start": now_ms - 3000,
                "events": events,
                "end": max(elapsed + random.randint(20, 90), 3000),
            }
        )

    # ------------------------------------------------------------------ chat

    @staticmethod
    def _payload(prompt: str, model: str) -> dict[str, Any]:
        return {
            "model": model,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": prompt}]}
            ],
            "canUseTools": False,
            "reasoningEffort": "none",
            "canUseApproxLocation": None,
            "canDelegateImageGeneration": None,
            "canShowGreeting": False,
        }

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    @staticmethod
    def _backoff(attempt: int) -> None:
        # DuckDuckGo's fraud cooldown outlives a couple of seconds; wait it out.
        delay = RETRY_SCHEDULE[min(attempt, len(RETRY_SCHEDULE) - 1)]
        time.sleep(delay)

    @staticmethod
    def _raise_for_status(resp: requests.Response, body: str) -> None:
        try:
            error = json.loads(body) if body else {}
        except json.JSONDecodeError:
            error = {}

        kind = str(error.get("type") or "")
        status = resp.status_code

        if status == 418:
            raise ChallengeError(
                f"Challenge rejected ({kind or 'ERR_CHALLENGE'}, "
                f"overrideCode={error.get('overrideCode')})",
                error.get("overrideCode"),
            )
        if status == 429:
            if "ERR_INPUT_LIMIT" in kind or "ERR_INPUT_LIMIT" in body:
                raise InputLimitError(
                    "Prompt too long: duck.ai caps a single turn at roughly 16k characters"
                )
            retry_after = None
            raw_retry = resp.headers.get("Retry-After")
            if raw_retry:
                try:
                    retry_after = float(raw_retry)
                except ValueError:
                    retry_after = None
            raise RateLimitError(
                f"Rate limited by duck.ai ({kind or 'HTTP 429'})", retry_after
            )
        if status == 404 and "ERR_MODEL_UNAVAILABLE" in body:
            raise APIError(
                "That model is not available; call DuckAI.list_models() for known ids",
                status,
            )
        raise APIError(
            f"duck.ai returned HTTP {status}: {(kind or body)[:300]}", status
        )

    def chat(
        self,
        prompt: str,
        model: str | None = None,
        *,
        max_retries: int | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream an answer, yielding ``{'type', 'content', 'finish_reason'}`` chunks.

        Retries on 418 (challenge / cooldown), 429 and network errors, fetching a
        fresh challenge each time as the protocol requires.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise InputLimitError(
                f"Prompt is {len(prompt)} characters; duck.ai caps a turn at ~{MAX_PROMPT_CHARS}"
            )

        target = resolve_model(model or self.model)
        attempts = max(
            1, int(max_retries if max_retries is not None else self.max_retries)
        )
        last_error: Exception | None = None

        for attempt in range(attempts):
            try:
                with self._lock:
                    self._throttle()
                    self._ensure_version()
                    solved = solve_challenge(self._fetch_challenge(), self.user_agent)
                    proof = self._build_proof(solved)
                    payload = self._payload(prompt, target)

                    resp = self._session.post(
                        BASE_URL + CHAT_PATH,
                        headers=self._headers(
                            **{
                                "Content-Type": "application/json",
                                "Accept": "text/event-stream",
                                "x-fe-signals": self._fe_signals(),
                                "x-ddg-journey-id": uuid.uuid4().hex,
                                "X-Vqd-Hash-1": proof,
                            }
                        ),
                        data=json.dumps(payload),
                        stream=True,
                        timeout=self.timeout,
                    )

                with resp:
                    if resp.status_code != 200:
                        self._raise_for_status(resp, resp.text)
                    yield from self._iter_stream(resp)
                return
            except InputLimitError:
                raise
            except (ChallengeError, RateLimitError, NetworkError, APIError) as exc:
                last_error = exc
                if (
                    isinstance(exc, APIError)
                    and exc.status_code
                    and exc.status_code < 500
                ):
                    raise
                if attempt + 1 >= attempts:
                    break
                self._backoff(attempt)
            except requests.RequestException as exc:
                last_error = NetworkError(f"Network error while streaming: {exc}")
                if attempt + 1 >= attempts:
                    break
                self._backoff(attempt)

        assert last_error is not None
        raise last_error

    def _iter_stream(
        self, resp: requests.Response
    ) -> Generator[dict[str, Any], None, None]:
        """Parse the SSE body with an incremental UTF-8 decoder.

        SSE frames carry no charset and ``iter_lines`` splits on buffer
        boundaries, which can cut a multi-byte character in half. Decoding
        incrementally keeps non-ASCII answers intact.
        """
        for line in self._decoded_lines(resp):
            event = self._parse_line(line)
            if event is _DONE:
                break
            if event is not None:
                yield event
        yield {"type": "text", "content": "", "finish_reason": "stop"}

    def _decoded_lines(self, resp: requests.Response) -> Generator[str, None, None]:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        buffer = ""
        for raw in resp.iter_content(chunk_size=2048):
            if not raw:
                continue
            buffer += decoder.decode(raw)
            while True:
                newline = buffer.find("\n")
                if newline < 0:
                    break
                line = buffer[:newline]
                buffer = buffer[newline + 1 :]
                yield line
        buffer += decoder.decode(b"", final=True)
        if buffer:
            yield buffer

    @staticmethod
    def _parse_line(line: str) -> dict[str, Any] | None:
        line = line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            return None

        data = line[5:].strip()
        if not data:
            return None
        if data == "[DONE]":
            return _DONE

        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            return None

        if isinstance(event, dict) and event.get("action") == "error":
            raise APIError(
                f"Upstream error frame: {event.get('type') or event}",
                event.get("status"),
            )

        message = event.get("message") if isinstance(event, dict) else None
        if message:
            return {"type": "text", "content": message, "finish_reason": None}
        return None

    def ask(self, prompt: str, model: str | None = None) -> str:
        """Convenience wrapper: run one turn and return the full text."""
        return "".join(
            chunk["content"]
            for chunk in self.chat(prompt, model)
            if chunk["type"] == "text"
        )

    def new_chat(
        self,
        system: str | None = None,
        model: str | None = None,
        max_chars: int = 15000,
    ) -> ChatSession:
        """Start a multi-turn conversation that is folded into single turns."""
        return ChatSession(self, system=system, model=model, max_chars=max_chars)


class ChatSession:
    """Multi-turn conversation on top of a single-turn endpoint.

    duck.ai rejects ``system``/``assistant`` roles, so history is kept here and
    prepended as plain text to the next user message.
    """

    def __init__(
        self,
        client: DuckAI,
        system: str | None = None,
        model: str | None = None,
        max_chars: int = 15000,
    ) -> None:
        self.client = client
        self.system = system
        self.model = resolve_model(model or client.model)
        self.max_chars = max_chars
        self.history: list[tuple[str, str]] = []

    def _fold(self, prompt: str) -> str:
        return fold_prompt(self.system, list(self.history), prompt, self.max_chars)

    def chat(self, prompt: str) -> Generator[dict[str, Any], None, None]:
        """Send one turn; history is updated once the answer completes."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string")

        folded = self._fold(prompt)
        parts: list[str] = []
        for chunk in self.client.chat(folded, self.model):
            if chunk["type"] == "text" and chunk["content"]:
                parts.append(chunk["content"])
            yield chunk

        answer = "".join(parts)
        if answer:
            self.history.append(("User", prompt))
            self.history.append(("Assistant", answer))

    def ask(self, prompt: str) -> str:
        return "".join(
            chunk["content"] for chunk in self.chat(prompt) if chunk["type"] == "text"
        )

    def reset(self) -> None:
        self.history.clear()
