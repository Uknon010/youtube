"""Hermetic tests for the live research providers.

No network: HTTP calls are monkeypatched with canned payloads so the parsing,
licence tagging, keyword filtering and retry behaviour are all exercised
deterministically. A separate opt-in marker can exercise the real endpoints.
"""

from __future__ import annotations

import pytest

from app.core.enums import SourceLicense
from app.core.errors import TransientError
from app.core.providers.base import ResearchQuery
from app.core.retry import RetryPolicy
from app.research.sources.rss import RSSResearchProvider, strip_html
from app.research.sources.wikipedia import (
    FallbackResearchProvider,
    WikipediaResearchProvider,
)

RSS_XML = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>feed</title>
<item><title>Local AI video pipelines win</title><link>https://example.com/1</link>
<description><![CDATA[<p>cpu render benchmarks</p>]]></description>
<pubDate>Tue, 06 Oct 2026 10:00:00 GMT</pubDate></item>
<item><title>Unrelated cooking post</title><link>https://example.com/2</link>
<description>pasta recipes</description>
<pubDate>Tue, 06 Oct 2026 11:00:00 GMT</pubDate></item>
</channel></rss>"""

ATOM_XML = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>feed</title>
<entry><title>Diffusion on CPU</title><link href="https://example.com/atom/1"/>
<summary>latency numbers for local inference</summary>
<updated>2026-10-06T09:00:00Z</updated></entry>
</feed>"""


# --------------------------------------------------------------------------- #
# RSS provider
# --------------------------------------------------------------------------- #
def test_rss_parses_items_and_keyword_filters(monkeypatch) -> None:
    provider = RSSResearchProvider(feeds=("https://feed.test/rss",), policy=RetryPolicy(attempts=1))
    monkeypatch.setattr(RSSResearchProvider, "_fetch", staticmethod(lambda url: RSS_XML))
    result = provider.research(ResearchQuery(text="ai video", max_results=1))
    assert len(result.documents) == 1
    doc = result.documents[0]
    assert doc.title == "Local AI video pipelines win"
    assert doc.url == "https://example.com/1"
    assert doc.publisher == "example.com"
    assert doc.permissively_licensed is True
    assert doc.license is SourceLicense.PERMITTED
    assert doc.published_at.startswith("2026-10-06")
    assert "cpu render benchmarks" in doc.text


def test_rss_parses_atom_entries(monkeypatch) -> None:
    provider = RSSResearchProvider(feeds=("https://feed.test/atom",), policy=RetryPolicy(attempts=1))
    monkeypatch.setattr(RSSResearchProvider, "_fetch", staticmethod(lambda url: ATOM_XML))
    result = provider.research(ResearchQuery(text="diffusion cpu", max_results=5))
    titles = [doc.title for doc in result.documents]
    assert "Diffusion on CPU" in titles
    doc = next(d for d in result.documents if d.title == "Diffusion on CPU")
    assert doc.url == "https://example.com/atom/1"
    assert doc.published_at.startswith("2026-10-06")


def test_strip_html_removes_tags() -> None:
    assert strip_html("<p>a & b</p>") == "a & b"
    assert strip_html("") == ""


def test_rss_transient_error_propagates(monkeypatch) -> None:
    provider = RSSResearchProvider(feeds=("https://down.test",), policy=RetryPolicy(attempts=1))

    def boom(url: str) -> str:
        raise TransientError("rss", f"HTTP 503 for {url}")

    monkeypatch.setattr(RSSResearchProvider, "_fetch", staticmethod(boom))
    with pytest.raises(TransientError):
        provider.research(ResearchQuery(text="anything", max_results=2))


def test_rss_degrades_to_empty_when_feed_has_no_items(monkeypatch) -> None:
    provider = RSSResearchProvider(feeds=("https://empty.test",), policy=RetryPolicy(attempts=1))
    monkeypatch.setattr(RSSResearchProvider, "_fetch", staticmethod(lambda url: "<rss></rss>"))
    result = provider.research(ResearchQuery(text="ai video", max_results=2))
    assert result.documents == ()


# --------------------------------------------------------------------------- #
# Wikipedia provider
# --------------------------------------------------------------------------- #
_WIKI_SEARCH = {"query": {"search": [{"title": "Diffusion model"}]}}
_WIKI_PAGE = {
    "query": {
        "pages": [
            {
                "pageid": 1234,
                "title": "Diffusion model",
                "fullurl": "https://en.wikipedia.org/wiki/Diffusion_model",
                "extract": "A diffusion model is a generative model. It learns structure by denoising step by step.",
            }
        ]
    }
}


def test_wikipedia_parses_and_tags_licence(monkeypatch) -> None:
    provider = WikipediaResearchProvider(policy=RetryPolicy(attempts=1))

    def fake_get(self, params):
        if params.get("list") == "search":
            return _WIKI_SEARCH
        return _WIKI_PAGE

    monkeypatch.setattr(WikipediaResearchProvider, "_get", fake_get)
    result = provider.research(ResearchQuery(text="diffusion model", max_results=1))
    assert len(result.documents) == 1
    doc = result.documents[0]
    assert doc.title == "Diffusion model"
    assert doc.publisher == "Wikipedia"
    assert doc.license is SourceLicense.CC_BY_SA
    assert doc.permissively_licensed is True
    assert doc.url.endswith("/Diffusion_model")
    assert "denoising" in doc.text
    assert result.raw == {"titles": ["Diffusion model"]}


def test_wikipedia_rate_limit_is_transient(monkeypatch) -> None:
    provider = WikipediaResearchProvider(policy=RetryPolicy(attempts=1))

    def boom(self, params):
        raise TransientError("wikipedia", "rate limited by Wikimedia")

    monkeypatch.setattr(WikipediaResearchProvider, "_get", boom)
    with pytest.raises(TransientError):
        provider.research(ResearchQuery(text="diffusion", max_results=1))


def test_wikipedia_skips_missing_pages(monkeypatch) -> None:
    provider = WikipediaResearchProvider(policy=RetryPolicy(attempts=1))

    def fake_get(self, params):
        if params.get("list") == "search":
            return {"query": {"search": [{"title": "Nothing"}]}}
        return {"query": {"pages": [{"title": "Nothing", "missing": True}]}}

    monkeypatch.setattr(WikipediaResearchProvider, "_get", fake_get)
    result = provider.research(ResearchQuery(text="nothing", max_results=1))
    assert result.documents == ()


# --------------------------------------------------------------------------- #
# fallback composite
# --------------------------------------------------------------------------- #
def test_fallback_uses_secondary_when_primary_fails() -> None:
    from app.research.sources.mock import MockResearchProvider

    class Exploding:
        name = "exploding"

        def research(self, query):
            raise TransientError("exploding", "network down")

    fallback = FallbackResearchProvider(primary=Exploding(), fallback=MockResearchProvider())
    result = fallback.research(ResearchQuery(text="anything interesting", max_results=2))
    assert result.documents
    assert result.provider == "mock"


def test_fallback_prefers_primary_result_when_available() -> None:
    from app.research.sources.mock import MockResearchProvider

    class Primary:
        name = "primary"

        def research(self, query):
            return __import__("app.core.providers.base", fromlist=["ResearchResult"]).ResearchResult(
                query=query.text,
                documents=(
                    __import__("app.core.providers.base", fromlist=["RetrievedDocument"]).RetrievedDocument(
                        source_id="p1", title="primary doc", url="https://p/1", text="primary content"
                    ),
                ),
                provider="primary",
            )

    fallback = FallbackResearchProvider(primary=Primary(), fallback=MockResearchProvider())
    result = fallback.research(ResearchQuery(text="whatever", max_results=1))
    assert result.provider == "primary"
    assert result.documents[0].source_id == "p1"