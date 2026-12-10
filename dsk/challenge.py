"""Runs the duck.ai "jsa" challenge in Node and returns its raw result.

DuckDuckGo hands out an obfuscated script that probes a handful of DOM
behaviours and turns them into numbers. Those numbers are verified server-side,
so the script has to be executed for real -- but it does not need a browser.
``solver/jsa.js`` runs it inside a Node ``vm`` context with a small DOM stub,
and this module is the thin Python wrapper around that subprocess.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Any

from .errors import ChallengeError

SOLVER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "solver", "jsa.js"
)
DEFAULT_TIMEOUT = 60.0


def find_node() -> str:
    """Locate the Node.js binary (``DUCKAI_NODE`` overrides the lookup)."""
    override = os.environ.get("DUCKAI_NODE")
    if override:
        return override
    found = shutil.which("node")
    if not found:
        raise ChallengeError(
            "Node.js was not found on PATH. Install Node.js >= 18 or set DUCKAI_NODE "
            "to the full path of the node executable."
        )
    return found


def solve(
    js_source: str, user_agent: str, timeout: float = DEFAULT_TIMEOUT
) -> dict[str, Any]:
    """Solve one challenge and return ``{server_hashes, client_hashes, signals, meta}``."""
    node = find_node()
    payload = json.dumps({"js": js_source, "userAgent": user_agent})

    try:
        proc = subprocess.run(
            [node, SOLVER_PATH],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise ChallengeError(f"Challenge solver timed out after {timeout:g}s") from exc
    except OSError as exc:
        raise ChallengeError(f"Could not start Node.js: {exc}") from exc

    stdout = (proc.stdout or "").strip()
    if not stdout:
        detail = (proc.stderr or "no output").strip()[:500]
        raise ChallengeError(f"Challenge solver produced no output: {detail}")

    try:
        result = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise ChallengeError(
            f"Challenge solver returned invalid JSON: {stdout[:300]}"
        ) from exc

    if not isinstance(result, dict):
        raise ChallengeError("Challenge solver returned an unexpected payload")

    if "__error" in result:
        raise ChallengeError(f"Challenge failed: {str(result['__error'])[:500]}")

    for key in ("server_hashes", "client_hashes", "meta"):
        if key not in result:
            raise ChallengeError(f"Challenge result is missing '{key}'")

    return result
