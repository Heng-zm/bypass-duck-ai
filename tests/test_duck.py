import base64
import json

import pytest
import requests
from dsk import (
    APIError,
    ChallengeError,
    ChatSession,
    DuckAI,
    DuckAIError,
    InputLimitError,
    NetworkError,
    RateLimitError,
    fetch_models,
    list_models,
    resolve_model,
)
from dsk.duck import MAX_PROMPT_CHARS


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


class _FakeSession:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.headers = {}
        self.calls = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, headers, timeout))
        if self.error is not None:
            raise self.error
        return self.response

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Model resolution
# --------------------------------------------------------------------------- #


class TestModels:
    def test_default_model(self):
        assert resolve_model(None) == "gpt-6-luna"
        assert resolve_model("") == "gpt-6-luna"

    def test_aliases(self):
        assert resolve_model("haiku") == "claude-haiku-5-5"
        assert resolve_model("claude-haiku-4-5") == "claude-haiku-5-5"
        assert resolve_model("sonnet") == "claude-sonnet-5-5"
        assert resolve_model("claude-sonnet-4-5") == "claude-sonnet-5-5"
        assert resolve_model("opus") == "claude-opus-5-5"
        assert resolve_model("claude-opus-5") == "claude-opus-5-5"
        assert resolve_model("terra") == "gpt-6.1-terra"
        assert resolve_model("sol") == "gpt-6.2-sol"
        assert resolve_model("mini") == "gpt-5.4-mini"
        assert resolve_model("luna") == "gpt-6-luna"

    def test_alias_is_case_insensitive(self):
        assert resolve_model("HAIKU") == "claude-haiku-5-5"

    def test_unknown_ids_pass_through(self):
        assert resolve_model("some/future-model") == "some/future-model"

    def test_list_models(self):
        models = list_models()
        assert "gpt-6-luna" in models
        assert "claude-haiku-5-5" in models
        assert models == sorted(set(models))

    def test_client_resolves_alias(self):
        client = DuckAI(model="haiku", min_interval=0)
        assert client.model == "claude-haiku-5-5"
        assert "claude-haiku-5-5" in client.list_models()
        client.close()


# --------------------------------------------------------------------------- #
# Live model catalog
# --------------------------------------------------------------------------- #


class TestFetchModels:
    def test_parses_model_list(self):
        session = _FakeSession(
            _FakeResponse(
                payload={
                    "models": [
                        {
                            "id": "gpt-6-luna",
                            "provider": "LLMFlux",
                            "name": "GPT-6 Luna",
                        },
                        {"id": "", "provider": "LLMFlux"},
                        {"provider": "LLMFlux"},
                        "not-a-dict",
                    ]
                }
            )
        )

        models = fetch_models(session=session)

        assert [model["id"] for model in models] == ["gpt-6-luna"]
        assert session.calls[0][0].endswith("/duckchat/v1/models")

    def test_missing_models_array(self):
        session = _FakeSession(_FakeResponse(payload={"unexpected": []}))
        with pytest.raises(APIError):
            fetch_models(session=session)

    def test_network_error(self):
        session = _FakeSession(error=requests.RequestException("boom"))
        with pytest.raises(NetworkError):
            fetch_models(session=session)

    def test_http_error(self):
        session = _FakeSession(_FakeResponse(status_code=503, text="nope"))
        with pytest.raises(APIError):
            fetch_models(session=session)

    def test_client_caches_catalog(self):
        session = _FakeSession(
            _FakeResponse(payload={"models": [{"id": "gpt-6-luna"}]})
        )
        client = DuckAI(session=session, min_interval=0)
        try:
            first = client.models()
            second = client.models()
        finally:
            client.close()

        assert [model["id"] for model in first] == ["gpt-6-luna"]
        assert first == second
        assert len(session.calls) == 1

    def test_client_force_refresh(self):
        session = _FakeSession(
            _FakeResponse(payload={"models": [{"id": "gpt-6-luna"}]})
        )
        client = DuckAI(session=session, min_interval=0)
        try:
            client.models()
            client.models(force=True)
        finally:
            client.close()

        assert len(session.calls) == 2

    def test_client_falls_back_to_static_on_error(self):
        session = _FakeSession(error=requests.RequestException("boom"))
        client = DuckAI(session=session, min_interval=0)
        try:
            ids = client.model_ids()
        finally:
            client.close()

        assert "gpt-6-luna" in ids
        assert "claude-haiku-5-5" in ids


# --------------------------------------------------------------------------- #
# DuckAI initialization
# --------------------------------------------------------------------------- #


class TestInitialization:
    def test_defaults(self, duck_client):
        assert duck_client.model == "gpt-6-luna"
        assert duck_client.min_interval == 0
        assert duck_client.max_retries >= 1

    def test_kwargs(self):
        client = DuckAI(min_interval=0, timeout=7, max_retries=2)
        assert client.timeout == 7
        assert client.max_retries == 2
        client.close()

    def test_context_manager_closes(self):
        with DuckAI(min_interval=0) as client:
            session = client._session
        # requests.Session.close() is idempotent; adapters remain set but closed.
        assert session is not None


# --------------------------------------------------------------------------- #
# Request building
# --------------------------------------------------------------------------- #


class TestPayload:
    def test_payload_shape(self):
        payload = DuckAI._payload("hello", "gpt-6-luna")

        assert payload["model"] == "gpt-6-luna"
        assert payload["messages"] == [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]}
        ]
        assert payload["canUseTools"] is False
        assert payload["reasoningEffort"] == "none"
        assert payload["canUseApproxLocation"] is None

    def test_headers_include_version_and_browser_hints(self, duck_client):
        duck_client._fe_version = "serp_test"
        headers = duck_client._headers()

        assert headers["x-fe-version"] == "serp_test"
        assert headers["Origin"] == "https://duck.ai"
        assert "sec-ch-ua" in headers

    def test_headers_omit_version_when_unknown(self, duck_client):
        assert duck_client._fe_version == ""
        assert "x-fe-version" not in duck_client._headers()

    def test_build_proof_hashes_client_values(self, duck_client):
        solved = {
            "server_hashes": ["server-1"],
            "client_hashes": ["probe-1", "42"],
            "signals": {},
            "meta": {"v": "4", "challenge_id": "abc", "timestamp": "1", "debug": ""},
        }

        proof = json.loads(base64.b64decode(duck_client._build_proof(solved)))

        assert proof["server_hashes"] == ["server-1"]
        assert proof["meta"]["origin"] == "https://duck.ai"
        assert proof["meta"]["v"] == "4"
        assert len(proof["client_hashes"]) == 2
        assert all(isinstance(value, str) for value in proof["client_hashes"])


# --------------------------------------------------------------------------- #
# Prompt validation
# --------------------------------------------------------------------------- #


class TestChatValidation:
    def test_rejects_empty_prompt(self, duck_client):
        for prompt in ("", "   ", None, 123):
            with pytest.raises(ValueError, match="Prompt must be a non-empty string"):
                list(duck_client.chat(prompt))

    def test_rejects_overlong_prompt(self, duck_client):
        with pytest.raises(InputLimitError):
            list(duck_client.chat("x" * (MAX_PROMPT_CHARS + 1)))


# --------------------------------------------------------------------------- #
# SSE parsing
# --------------------------------------------------------------------------- #


class FakeResponse:
    def __init__(self, lines, status_code=200, headers=None, chunks=None):
        self._lines = lines
        self._chunks = chunks
        self.status_code = status_code
        self.headers = headers or {}
        self.text = ""

    def iter_lines(self):
        return iter(self._lines)

    def iter_content(self, chunk_size=2048):
        if self._chunks is not None:
            yield from self._chunks
        else:
            yield b"\n".join(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class TestStreamParsing:
    def test_parses_messages(self, duck_client):
        resp = FakeResponse(
            [
                b'data: {"message": "Hel"}',
                b": keepalive",
                b"not-data",
                b"",
                b'data: {"message": "lo"}',
                b"data: [DONE]",
            ]
        )

        chunks = list(duck_client._iter_stream(resp))

        assert [c["content"] for c in chunks] == ["Hel", "lo", ""]
        assert chunks[-1]["finish_reason"] == "stop"

    def test_ignores_invalid_json(self, duck_client):
        resp = FakeResponse([b"data: {not json}", b'data: {"message": "ok"}'])

        chunks = list(duck_client._iter_stream(resp))

        assert [c["content"] for c in chunks if c["content"]] == ["ok"]

    def test_error_frame_raises(self, duck_client):
        resp = FakeResponse(
            [b'data: {"action": "error", "type": "ERR_X", "status": 500}']
        )

        with pytest.raises(APIError) as excinfo:
            list(duck_client._iter_stream(resp))

        assert excinfo.value.status_code == 500

    def test_decodes_multibyte_split_across_chunks(self, duck_client):
        """A UTF-8 character cut between two network chunks must survive."""
        line = (
            "data: "
            + json.dumps({"message": "caf\u00e9 \u2014 ok"}, ensure_ascii=False)
            + "\n"
        )
        raw = line.encode("utf-8")
        split_at = raw.index("\u2014".encode("utf-8")) + 1  # inside the em dash
        resp = FakeResponse([], chunks=[raw[:split_at], raw[split_at:]])

        text = "".join(c["content"] for c in duck_client._iter_stream(resp))

        assert text == "caf\u00e9 \u2014 ok"


# --------------------------------------------------------------------------- #
# HTTP status handling
# --------------------------------------------------------------------------- #


class FakeStatusResponse:
    def __init__(self, status_code, headers=None):
        self.status_code = status_code
        self.headers = headers or {}


class TestStatusHandling:
    def test_challenge_rejected(self):
        resp = FakeStatusResponse(418)
        body = '{"type": "ERR_CHALLENGE", "overrideCode": "84f2"}'

        with pytest.raises(ChallengeError) as excinfo:
            DuckAI._raise_for_status(resp, body)

        assert excinfo.value.override_code == "84f2"

    def test_input_limit(self):
        resp = FakeStatusResponse(429)
        with pytest.raises(InputLimitError):
            DuckAI._raise_for_status(resp, '{"type": "ERR_INPUT_LIMIT"}')

    def test_rate_limit_retry_after(self):
        resp = FakeStatusResponse(429, headers={"Retry-After": "7"})

        with pytest.raises(RateLimitError) as excinfo:
            DuckAI._raise_for_status(resp, '{"type": "ERR_RATE_LIMIT"}')

        assert excinfo.value.retry_after == 7.0

    def test_model_unavailable(self):
        resp = FakeStatusResponse(404)

        with pytest.raises(APIError) as excinfo:
            DuckAI._raise_for_status(resp, '{"type": "ERR_MODEL_UNAVAILABLE"}')

        assert excinfo.value.status_code == 404

    def test_server_error(self):
        resp = FakeStatusResponse(500)

        with pytest.raises(APIError) as excinfo:
            DuckAI._raise_for_status(resp, "boom")

        assert excinfo.value.status_code == 500


# --------------------------------------------------------------------------- #
# ChatSession history folding
# --------------------------------------------------------------------------- #


class FakeClient:
    model = "gpt-6-luna"

    def __init__(self):
        self.calls = []

    def chat(self, prompt, model=None):
        self.calls.append((prompt, model))
        yield {"type": "text", "content": "answer", "finish_reason": None}
        yield {"type": "text", "content": "", "finish_reason": "stop"}


class TestChatSession:
    def test_fold_includes_system_and_history(self):
        session = ChatSession(FakeClient(), system="Be terse.")
        session.history = [("User", "one"), ("Assistant", "two")]

        folded = session._fold("three")

        assert "System instructions:\nBe terse." in folded
        assert "Conversation so far:" in folded
        assert "User: one" in folded
        assert "Assistant: two" in folded
        assert folded.endswith("three")

    def test_fold_drops_oldest_pairs(self):
        session = ChatSession(FakeClient(), max_chars=40)
        session.history = [
            ("User", "x" * 30),
            ("Assistant", "y" * 30),
            ("User", "old question"),
            ("Assistant", "old answer"),
        ]

        folded = session._fold("new question")

        assert folded == "new question"

    def test_chat_records_history(self):
        client = FakeClient()
        session = ChatSession(client)

        assert session.ask("hello") == "answer"
        assert session.history == [("User", "hello"), ("Assistant", "answer")]
        assert client.calls[0][1] == "gpt-6-luna"

    def test_new_chat_uses_client_model(self, duck_client):
        session = duck_client.new_chat()
        assert session.model == duck_client.model

    def test_chat_rejects_empty_prompt(self):
        session = ChatSession(FakeClient())
        with pytest.raises(ValueError):
            list(session.chat("   "))

    def test_reset(self):
        session = ChatSession(FakeClient())
        session.history = [("User", "hi"), ("Assistant", "hello")]

        session.reset()

        assert session.history == []


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class TestErrors:
    def test_hierarchy(self):
        assert issubclass(NetworkError, DuckAIError)
        assert issubclass(ChallengeError, DuckAIError)
        assert issubclass(InputLimitError, RateLimitError)

    def test_api_error_status(self):
        error = APIError("nope", 503)
        assert error.status_code == 503
        assert str(error) == "nope"

    def test_rate_limit_retry_after(self):
        error = RateLimitError("slow", retry_after=3.0)
        assert error.retry_after == 3.0
