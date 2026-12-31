"""DuckDuckGo fallback order, with a scripted search client."""

from unittest.mock import patch

import pytest
from ddgs.exceptions import DDGSException

from src.tools.web_tool import search_web

GOOD = {"title": "t", "href": "https://europa.eu/a", "body": "b"}


def client(script):
    class Fake:
        calls = []

        def __init__(self, **_): ...
        def __enter__(self): return self
        def __exit__(self, *_): ...

        def _search(self, kind, backend):
            self.calls.append((kind, backend))
            outcome = script.get((kind, backend), DDGSException("No results found."))
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        def text(self, *_, backend, **__): return self._search("text", backend)
        def news(self, *_, backend, **__): return self._search("news", backend)

    return Fake


@pytest.mark.parametrize("topic,script,used", [
    ("news", {("text", "auto"): [GOOD]}, ("text", "auto")),  # empty news raises, text must still run
    ("general", {("text", "auto"): [{**GOOD, "href": "/go/v1/x"}], ("text", "yahoo"): [GOOD]}, ("text", "yahoo")),
])
def test_falls_back_to_a_usable_backend(topic, script, used):
    fake = client(script)
    with patch("ddgs.DDGS", fake):
        result = search_web("q", topic=topic, provider="ddgs")
    assert result["ok"] and result["sources"][0]["url"] == GOOD["href"] and fake.calls[-1] == used


def test_total_failure_is_reported_after_three_attempts():
    fake = client({})
    with patch("ddgs.DDGS", fake):
        result = search_web("q", provider="ddgs")
    assert not result["ok"] and "No results found" in result["error"] and len(fake.calls) == 3
