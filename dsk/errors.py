"""Exception hierarchy for the duck.ai client."""

from typing import Optional


class DuckAIError(Exception):
    """Base class for every error raised by this package."""


class NetworkError(DuckAIError):
    """The HTTP request failed (DNS, TLS, timeout, connection reset)."""


class ChallengeError(DuckAIError):
    """The anti-bot challenge was rejected or could not be solved."""

    def __init__(self, message: str, override_code: Optional[str] = None):
        super().__init__(message)
        self.override_code = override_code


class RateLimitError(DuckAIError):
    """DuckDuckGo is throttling this client (HTTP 429)."""

    def __init__(self, message: str, retry_after: Optional[float] = None):
        super().__init__(message)
        self.retry_after = retry_after


class InputLimitError(RateLimitError):
    """The prompt exceeded the upstream ~16k character ceiling."""


class APIError(DuckAIError):
    """The endpoint answered with an unexpected status or error frame."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code
