# duck.ai client

An unofficial Python client for **DuckDuckGo AI Chat** (`https://duck.ai`).

No account, no API key, no browser. Responses stream token by token, and
multi-turn conversations are kept client-side on top of duck.ai's single-turn
endpoint.

> This project is not affiliated with DuckDuckGo. `duck.ai` has no public API,
> so this can break whenever the site changes. Use it for personal or
> educational purposes and respect DuckDuckGo's terms of service.

## Features

- 🔑 **No account or token** — duck.ai's free models are anonymous
- 🌊 **Streaming** — token-by-token SSE output
- 💬 **Multi-turn sessions** — history is folded into each request
- 🧩 **Model selection** — live catalog of GPT, Claude, Mistral, GPT-OSS, Gemma
- 🔌 **OpenAI-compatible server** — generated base URL + API key for CLI tools
- 🛡️ **Clear errors** — network, challenge, input-limit, rate-limit and API errors

## Requirements

- Python 3.10+
- Node.js **18 or newer** on `PATH` (runs duck.ai's anti-bot challenge)

If Node.js lives somewhere unusual, set `DUCKAI_NODE` to the full executable
path.

## Installation

```bash
# Install as a package (recommended)
pip install -e .

# Or, for development (adds ruff, pytest, coverage):
pip install -e ".[dev]"

# Minimal deps only, no packaging:
pip install -r requirements.txt
```

Installing provides two console commands:

| Command | Same as |
| --- | --- |
| `duckai` | `python -m dsk` |
| `duckai-serve` | `python -m dsk.serve` |

## Quick start

```python
from dsk import DuckAI

ai = DuckAI(model="gpt-6-luna")

for chunk in ai.chat("Explain quantum computing in one sentence."):
    print(chunk["content"], end="", flush=True)

# Or collect the whole answer:
print(ai.ask("What is 2+2?"))
```

Multi-turn conversation:

```python
from dsk import DuckAI

ai = DuckAI()
session = ai.new_chat(system="Answer briefly.")
session.ask("My name is Nico.")
print(session.ask("What is my name?"))  # "Nico"
```

## OpenAI-compatible server

Start a local API server:

```powershell
python -m dsk.serve
```

It generates an API key and prints the values to use:

```text
duck.ai API server
  Base URL:   http://127.0.0.1:8000/v1
  API key:    sk-duck-...
  Model:      gpt-6-luna
  OpenAI:     /v1/chat/completions
  Anthropic:  /v1/messages
  Header:     Authorization: Bearer <key>  (or x-api-key)
```

Point any OpenAI-compatible tool at them:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=sk-duck-...
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-6-luna","messages":[{"role":"user","content":"Hello"}]}'
```

Endpoints: `GET /health`, `GET /v1/models` (the live duck.ai catalog,
cached for five minutes), `POST /v1/chat/completions` (OpenAI), and
`POST /v1/messages` + `POST /v1/messages/count_tokens` (Anthropic). One duck.ai
client is shared, so requests are serialised and throttled.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8000` | Port |
| `--model` | `gpt-6-luna` | Default model |
| `--key` | generated | API key (`DUCKAI_API_KEY` also works) |
| `--no-auth` | off | Disable the key check (localhost only) |
| `--min-interval` | `30` | Seconds between duck.ai requests |
| `--max-retries` | `3` | Retries when duck.ai throttles |

## CLI

```powershell
python -m dsk.cli "What is 2+2?"
python -m dsk.cli            # interactive mode
```

Talk to a running server instead of duck.ai directly:

```powershell
python -m dsk.cli --url http://127.0.0.1:8000/v1 --key sk-duck-... "Hi"
```

`--model`, `--system`, `DUCKAI_MODEL`, `OPENAI_BASE_URL` and `OPENAI_API_KEY`
are honoured.

List every model duck.ai currently offers (the same data behind `/v1/models`):

```powershell
python -m dsk.cli --models
python -m dsk.cli --url http://127.0.0.1:8000/v1 --key sk-duck-... --models
```

## Claude Code

The server also speaks the Anthropic Messages API, which Claude Code uses.
`ANTHROPIC_BASE_URL` takes the **origin only** — no `/v1`:

```powershell
$env:ANTHROPIC_BASE_URL   = "http://127.0.0.1:8000"
$env:ANTHROPIC_AUTH_TOKEN = "sk-duck-..."   # sent as Authorization: Bearer
$env:ANTHROPIC_MODEL      = "claude-haiku-5-5"

claude
```

`ANTHROPIC_API_KEY` also works (sent as `x-api-key`). Requests go to
`/v1/messages?beta=true`; Claude model ids are mapped to duck.ai models.
Claude Code sends a very large system prompt (~20k characters), so it is
trimmed to duck.ai's ~16k turn limit before sending.

> ⚠️ duck.ai has no tool calling or file access. Claude Code connects and
> answers prompts, but its file-editing/agent tools will not work.

## OpenCode

OpenCode V2 uses the OpenAI-compatible endpoint. Add a custom provider to
`opencode.json` (project) or `~/.config/opencode/opencode.json` (global):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "duckai/gpt-6-luna",
  "providers": {
    "duckai": {
      "name": "duck.ai",
      "env": ["DUCKAI_API_KEY"],
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8000/v1",
      },
      "models": {
        "gpt-6-luna": {
          "name": "GPT-6 Luna",
          "capabilities": { "tools": false },
        },
        "claude-haiku-5-5": {
          "name": "Claude Haiku 5.5",
          "capabilities": { "tools": false },
        },
      },
    },
  },
}
```

Then set the key and start OpenCode from the same shell:

```powershell
$env:DUCKAI_API_KEY = "sk-duck-..."
opencode
```

Pick `duckai/gpt-6-luna` in `/models`. `capabilities.tools: false` keeps
OpenCode from expecting tool calls, which duck.ai does not support.

## Models

`GET /v1/models` and `python -m dsk.cli --models` return duck.ai's live catalog
(fetched from `https://duck.ai/duckchat/v1/models` and cached for five
minutes). Bundled aliases and their upstream ids:

| Alias | Model id |
| --- | --- |
| `luna` / `gpt-6` | `gpt-6-luna` (default) |
| `terra` | `gpt-6.1-terra` |
| `sol` | `gpt-6.2-sol` |
| `mini` / `nano` | `gpt-5.4-mini` |
| `claude` / `haiku` | `claude-haiku-5-5` |
| `sonnet` | `claude-sonnet-5-5` |
| `opus` | `claude-opus-5-5` |
| `mistral` | `mistral-small-2603` |
| `oss` / `gpt-oss` | `tinfoil/gpt-oss-120b` |
| `gemma` | `tinfoil/gemma4-31b` |

```python
from dsk import fetch_models, list_models, resolve_model

print([m["id"] for m in fetch_models()])  # live catalog from duck.ai
print(list_models())  # bundled ids (offline fallback)
print(resolve_model("haiku"))  # claude-haiku-5-5
```

`DuckAI.models()` caches the live catalog per client; if duck.ai is unreachable
it falls back to the last result, then to the bundled aliases. Unknown ids are
passed through unchanged, so new upstream models work without a code change.
Paid models require a Duck.ai subscription session and are rejected by the
server without one.

## Sessions and history

duck.ai's endpoint is effectively single-turn. `ChatSession` keeps the
conversation locally and folds it into each request. When the result would
exceed the ~16k character limit it drops the oldest exchanges, then trims the
system block, and only trims the prompt itself as a last resort.

```python
from dsk import DuckAI

ai = DuckAI()
session = ai.new_chat()
session.ask("Remember: the code word is ORANGE.")
print(session.ask("What is the code word?"))  # "ORANGE"
session.reset()
```

## Rate limits

duck.ai is anonymous but strict: it scores requests and answers with HTTP 418
`ERR_CHALLENGE` when it decides you look eager. Measured on a clean IP:

- **~30s between turns is reliable.** The client spaces requests by
  `min_interval` (default `30.0`) and serialises them behind a lock.
- **Every rejected request extends a cooldown** of up to ~2 minutes. Retrying
  hard makes it last longer, which is why the default only retries a couple of
  times and then raises.
- **The user agent matters.** A current desktop Chrome string (`Chrome/149`)
  passes; older ones are refused outright with override code `d78d`.

If you hit `ChallengeError` repeatedly, stop for a couple of minutes and resume
with `DuckAI(min_interval=30)`. Shared/datacenter IPs are throttled sooner.

```python
ai = DuckAI(min_interval=60)  # be extra polite
ai = DuckAI(min_interval=0)  # only if you know your IP is not scored
```

## Error handling

```python
from dsk import (
    APIError,
    ChallengeError,
    DuckAI,
    InputLimitError,
    NetworkError,
    RateLimitError,
)

try:
    print(DuckAI().ask("Hello"))
except RateLimitError as exc:
    print("Slow down:", exc, "retry after", exc.retry_after)
except InputLimitError:
    print("Prompt is longer than duck.ai's ~16k character limit")
except ChallengeError:
    print("Anti-bot challenge failed; make sure Node.js >= 18 is on PATH")
except NetworkError as exc:
    print("Network problem:", exc)
except APIError as exc:
    print("Upstream error", exc.status_code, exc)
```

## How it works

1. `GET https://duck.ai/` — read the current front-end version.
2. `GET /duckchat/v1/status` — receive a JavaScript challenge in
   `x-vqd-hash-1`.
3. Solve the challenge in a Node `vm` sandbox (`dsk/solver/jsa.js`) with a small
   DOM shim.
4. `POST /duckchat/v1/chat` with the solved proof and parse the SSE stream.

Requests are serialised, and 418/429 responses are retried with backoff. The
free tier throttles bursts, so a multi-turn conversation can take a while.

## Development

```bash
python -m pytest tests -q
```

Tests are offline; they mock the HTTP and challenge layers.

## License

MIT — see `LICENSE`. The duck.ai challenge solver is an independent
reverse-engineering effort and is not provided or endorsed by DuckDuckGo.
