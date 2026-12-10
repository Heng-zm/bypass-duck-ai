import json
import threading
from contextlib import contextmanager

import pytest
import requests
from dsk.duck import list_models as static_list_models
from dsk.errors import RateLimitError
from dsk.serve import (
    anthropic_prompt,
    create_server,
    fold_messages,
    generate_key,
    resolve_request_model,
)

KEY = "test-key"


class FakeClient:
    model = "gpt-6-luna"

    def __init__(self, error=None, models=None):
        self.calls = []
        self.model_calls = 0
        self.error = error
        if models is None:
            models = [
                {"id": model_id, "provider": "duck.ai", "name": model_id}
                for model_id in static_list_models()
            ]
        self._models = models

    def models(self, force=False):
        self.model_calls += 1
        return list(self._models)

    def chat(self, prompt, model=None):
        self.calls.append((prompt, model))
        if self.error is not None:
            raise self.error
        yield {"type": "text", "content": "Hello", "finish_reason": None}
        yield {"type": "text", "content": " world", "finish_reason": None}
        yield {"type": "text", "content": "", "finish_reason": "stop"}

    def close(self):
        pass


@contextmanager
def serve(client, api_key=KEY):
    server = create_server("127.0.0.1", 0, client=client, api_key=api_key)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        yield f"http://{host}:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def auth(key=KEY):
    return {"Authorization": f"Bearer {key}"}


# --------------------------------------------------------------------------- #
# Prompt folding
# --------------------------------------------------------------------------- #


class TestFoldMessages:
    def test_system_history_and_prompt(self):
        prompt = fold_messages(
            [
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "two"},
                {"role": "user", "content": "three"},
            ]
        )

        assert "System instructions:\nBe terse." in prompt
        assert "Conversation so far:" in prompt
        assert "User: one" in prompt
        assert "Assistant: two" in prompt
        assert prompt.endswith("three")

    def test_multipart_content(self):
        prompt = fold_messages(
            [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
        )

        assert prompt == "hello"

    def test_empty_messages(self):
        for messages in ([], None, "nope"):
            with pytest.raises(ValueError):
                fold_messages(messages)

    def test_requires_user_message(self):
        with pytest.raises(ValueError):
            fold_messages([{"role": "system", "content": "only system"}])

    def test_drops_oldest_pairs(self):
        prompt = fold_messages(
            [
                {"role": "user", "content": "x" * 100},
                {"role": "assistant", "content": "y" * 100},
                {"role": "user", "content": "new"},
            ],
            max_chars=50,
        )

        assert prompt == "new"


# --------------------------------------------------------------------------- #
# HTTP API
# --------------------------------------------------------------------------- #


class TestModelsEndpoint:
    def test_lists_models(self):
        with serve(FakeClient()) as base:
            response = requests.get(base + "/models", headers=auth(), timeout=10)

        assert response.status_code == 200
        ids = [model["id"] for model in response.json()["data"]]
        assert "gpt-6-luna" in ids
        assert "claude-haiku-5-5" in ids

    def test_lists_live_models(self):
        client = FakeClient(
            models=[
                {"id": "gpt-6.1-terra", "provider": "LLMFlux", "name": "GPT-6.1 Terra"},
                {
                    "id": "tinfoil/gemma4-31b",
                    "provider": "LLMFlux",
                    "name": "Gemma 4 31B",
                },
            ]
        )
        with serve(client) as base:
            response = requests.get(base + "/models", headers=auth(), timeout=10)

        data = response.json()["data"]
        assert response.status_code == 200
        assert [model["id"] for model in data] == [
            "gpt-6.1-terra",
            "tinfoil/gemma4-31b",
        ]
        assert data[0]["display_name"] == "GPT-6.1 Terra"
        assert data[0]["provider"] == "LLMFlux"

    def test_requires_api_key(self):
        with serve(FakeClient()) as base:
            missing = requests.get(base + "/models", timeout=10)
            wrong = requests.get(base + "/models", headers=auth("wrong"), timeout=10)

        assert missing.status_code == 401
        assert wrong.status_code == 401
        assert missing.json()["error"]["type"] == "authentication_error"

    def test_auth_can_be_disabled(self):
        with serve(FakeClient(), api_key="") as base:
            response = requests.get(base + "/models", timeout=10)

        assert response.status_code == 200

    def test_catalog_is_cached(self):
        client = FakeClient()
        server = create_server("127.0.0.1", 0, client=client, api_key=KEY)
        try:
            first = server.model_entries()
            second = server.model_entries()
        finally:
            server.server_close()

        assert first is second
        assert client.model_calls == 1

    def test_force_refresh_bypasses_cache(self):
        client = FakeClient()
        server = create_server("127.0.0.1", 0, client=client, api_key=KEY)
        try:
            server.model_entries()
            server.model_entries(force=True)
        finally:
            server.server_close()

        assert client.model_calls == 2


class TestChatCompletions:
    def test_non_streaming(self):
        client = FakeClient()
        with serve(client) as base:
            response = requests.post(
                base + "/chat/completions",
                headers=auth(),
                json={
                    "model": "haiku",
                    "messages": [
                        {"role": "system", "content": "Be nice."},
                        {"role": "user", "content": "hi"},
                    ],
                },
                timeout=10,
            )

        data = response.json()
        assert response.status_code == 200
        assert data["object"] == "chat.completion"
        assert data["choices"][0]["message"]["content"] == "Hello world"
        assert data["choices"][0]["finish_reason"] == "stop"
        assert client.calls[0][1] == "claude-haiku-5-5"
        assert "System instructions:\nBe nice." in client.calls[0][0]

    def test_streaming(self):
        with serve(FakeClient()) as base:
            with requests.post(
                base + "/chat/completions",
                headers=auth(),
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
                stream=True,
                timeout=10,
            ) as response:
                parts = []
                saw_done = False
                for raw in response.iter_lines():
                    if not raw:
                        continue
                    line = raw.decode("utf-8").strip()
                    if line == "data: [DONE]":
                        saw_done = True
                        break
                    event = json.loads(line[len("data: ") :])
                    for choice in event.get("choices") or []:
                        parts.append((choice.get("delta") or {}).get("content") or "")

        assert response.status_code == 200
        assert "".join(parts) == "Hello world"
        assert saw_done

    def test_invalid_body(self):
        with serve(FakeClient()) as base:
            response = requests.post(
                base + "/chat/completions",
                headers=auth(),
                json={"messages": []},
                timeout=10,
            )

        assert response.status_code == 400
        assert "messages" in response.json()["error"]["message"]

    def test_rate_limit_is_mapped(self):
        client = FakeClient(error=RateLimitError("slow down", retry_after=5))
        with serve(client) as base:
            response = requests.post(
                base + "/chat/completions",
                headers=auth(),
                json={"messages": [{"role": "user", "content": "hi"}]},
                timeout=10,
            )

        assert response.status_code == 429
        assert response.json()["error"]["type"] == "upstream_error"

    def test_unknown_path(self):
        with serve(FakeClient()) as base:
            response = requests.post(
                base + "/nope", headers=auth(), json={}, timeout=10
            )

        assert response.status_code == 404

    def test_request_without_model_skips_catalog(self):
        client = FakeClient()
        with serve(client) as base:
            response = requests.post(
                base + "/chat/completions",
                headers=auth(),
                json={"messages": [{"role": "user", "content": "hi"}]},
                timeout=10,
            )

        assert response.status_code == 200
        assert client.model_calls == 0


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class TestHelpers:
    def test_generated_key_shape(self):
        key = generate_key()
        assert key.startswith("sk-duck-")
        assert len(key) > 20
        assert key != generate_key()

    def test_create_server_generates_key(self):
        client = FakeClient()
        server = create_server("127.0.0.1", 0, client=client, api_key=None)
        try:
            assert server.api_key.startswith("sk-duck-")
            assert server.model == "gpt-6-luna"
        finally:
            server.server_close()

    def test_resolve_request_model_maps_claude_ids(self):
        assert (
            resolve_request_model("claude-sonnet-4-5-20250929", "gpt-6-luna")
            == "claude-sonnet-5-5"
        )
        assert resolve_request_model("claude-opus-5", "gpt-6-luna") == "claude-opus-5-5"

    def test_resolve_request_model_keeps_known_ids(self):
        assert resolve_request_model("haiku", "gpt-6-luna") == "claude-haiku-5-5"
        assert resolve_request_model("gpt-5.4-mini", "gpt-6-luna") == "gpt-5.4-mini"

    def test_fold_trims_oversized_system_prompt(self):
        prompt = fold_messages(
            [
                {"role": "system", "content": "S" * 30000},
                {"role": "user", "content": "keep me"},
            ],
            max_chars=1000,
        )
        assert len(prompt) <= 1000
        assert prompt.endswith("keep me")
        assert "system prompt truncated" in prompt

    def test_fold_trims_huge_prompt_as_last_resort(self):
        prompt = fold_messages(
            [{"role": "user", "content": "U" * 5000}],
            max_chars=500,
        )
        assert len(prompt) <= 500
        assert prompt.endswith("...[truncated]")


# --------------------------------------------------------------------------- #
# Anthropic Messages API (Claude Code)
# --------------------------------------------------------------------------- #


class TestAnthropicMessages:
    def test_anthropic_prompt(self):
        prompt = anthropic_prompt(
            {
                "system": [{"type": "text", "text": "Be terse."}],
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "one"}]},
                    {"role": "assistant", "content": "two"},
                    {"role": "user", "content": "three"},
                ],
            }
        )

        assert "System instructions:\nBe terse." in prompt
        assert "User: one" in prompt
        assert "Assistant: two" in prompt
        assert prompt.endswith("three")

    def test_inline_system_message_is_folded(self):
        prompt = anthropic_prompt(
            {
                "system": [{"type": "text", "text": "Top level."}],
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "system", "content": "Inline context."},
                ],
            }
        )

        assert "System instructions:\nTop level.\n\nInline context." in prompt
        assert prompt.endswith("hello")

    def test_non_streaming_with_x_api_key(self):
        client = FakeClient()
        with serve(client) as base:
            response = requests.post(
                base + "/messages?beta=true",
                headers={"x-api-key": KEY, "anthropic-version": "2023-06-01"},
                json={
                    "model": "claude-sonnet-4-5-20250929",
                    "max_tokens": 100,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                timeout=10,
            )

        data = response.json()
        assert response.status_code == 200
        assert data["type"] == "message"
        assert data["role"] == "assistant"
        assert data["content"] == [{"type": "text", "text": "Hello world"}]
        assert data["stop_reason"] == "end_turn"
        assert client.calls[0][1] == "claude-sonnet-5-5"

    def test_streaming_events(self):
        with serve(FakeClient()) as base:
            with requests.post(
                base + "/messages",
                headers={"x-api-key": KEY},
                json={
                    "model": "claude-sonnet-4-5-20250929",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                stream=True,
                timeout=10,
            ) as response:
                events = []
                text = []
                for raw in response.iter_lines():
                    if not raw:
                        continue
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:].strip())
                    events.append(event["type"])
                    if event["type"] == "content_block_delta":
                        text.append(event["delta"]["text"])

        assert response.status_code == 200
        assert "".join(text) == "Hello world"
        assert events[0] == "message_start"
        assert events[-1] == "message_stop"
        assert "content_block_delta" in events

    def test_count_tokens(self):
        with serve(FakeClient()) as base:
            response = requests.post(
                base + "/messages/count_tokens",
                headers={"x-api-key": KEY},
                json={"messages": [{"role": "user", "content": "hello there"}]},
                timeout=10,
            )

        assert response.status_code == 200
        assert response.json()["input_tokens"] >= 1

    def test_requires_key(self):
        with serve(FakeClient()) as base:
            response = requests.post(
                base + "/messages",
                json={"messages": [{"role": "user", "content": "hi"}]},
                timeout=10,
            )

        assert response.status_code == 401
        assert response.json()["type"] == "error"

    def test_head_and_info_probes(self):
        with serve(FakeClient()) as base:
            head = requests.head(base.rsplit("/v1", 1)[0] + "/health", timeout=10)
            info = requests.get(base, timeout=10)
            unknown = requests.head(base.rsplit("/v1", 1)[0] + "/api/hello", timeout=10)

        assert head.status_code == 200
        assert info.status_code == 200
        assert info.json()["anthropic"] == "/v1/messages"
        assert unknown.status_code == 404
