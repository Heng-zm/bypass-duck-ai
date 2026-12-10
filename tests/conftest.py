import pytest

from dsk import DuckAI


@pytest.fixture
def duck_client():
    """An offline DuckAI instance (constructing it performs no network I/O)."""
    client = DuckAI(min_interval=0)
    yield client
    client.close()
