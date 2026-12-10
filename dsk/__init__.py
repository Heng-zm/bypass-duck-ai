"""duck.ai client -- anonymous, free access to DuckDuckGo's AI chat.

No account, no token, no browser. Requires Node.js >= 18 on PATH for the
anti-bot challenge; everything else is plain Python + requests.
"""

from .challenge import find_node, solve
from .duck import (
    DEFAULT_MIN_INTERVAL,
    DEFAULT_MODEL,
    DEFAULT_USER_AGENT,
    MODELS,
    ChatSession,
    DuckAI,
    fetch_models,
    list_models,
    resolve_model,
)
from .errors import (
    APIError,
    ChallengeError,
    DuckAIError,
    InputLimitError,
    NetworkError,
    RateLimitError,
)

__version__ = "2.0.0"

__all__ = [
    "DuckAI",
    "ChatSession",
    "MODELS",
    "DEFAULT_MODEL",
    "DEFAULT_USER_AGENT",
    "DEFAULT_MIN_INTERVAL",
    "list_models",
    "fetch_models",
    "resolve_model",
    "solve",
    "find_node",
    "DuckAIError",
    "APIError",
    "ChallengeError",
    "InputLimitError",
    "NetworkError",
    "RateLimitError",
    "__version__",
]
