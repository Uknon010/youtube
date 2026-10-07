"""RSS/Atom feed research source for first-party announcements and blogs.

Feeds are the cheapest way to track a topic without an API key: blogs, release
notes and standards-body feeds publish Atom/RSS under permissive terms. Every
result is marked as an allowed *reference* (facts, not source footage), and the
feed URL itself is recorded for attribution.
"""

from __future__ import annotations

import re
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

from app.core.enums import Capability, SourceLicense
from app.core.errors import TransientError
from app.core.logging import get_logger
from app.core.providers.base import (
    ResearchProvider,
    ResearchQuery,
    ResearchResult,
    RetrievedDocument,
)
from app.core.providers.registry import register
from app.core.retry import RetryPolicy, run_with_retry

_logger = get_logger("research.rss")

DEFAULT_FEEDS: tuple[str, ...] = (
    "https://hnrss.org/newest?q=AI+video+generation&count=25",
    "https://export.arxiv.org/rss/cs.CV?0",
)

_TAG_RE = re.compile(r"<[^>]+>")


def strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", _TAG_RE.sub(" ", text or "")).strip()


@register(Capability.RESEARCH, "rss", description="Public RSS/Atom feeds (no key)")
class RSSResearchProvider(ResearchProvider):
    """Keyword-filtered feed reader."""

    name = "rss"

    def __init__(
        self,
        feeds: tuple[str, ...] = DEFAULT_FEEDS,
        *,
        user_agent: str = "youtube-ai-factory/0.1",
        timeout: float = 20.0,
        max_words: int = 600,
        policy: RetryPolicy | None = None,
    ) -> None:
        self.feeds = feeds
        self.user_agent = user_agent
        self.timeout = timeout
        self.max_words = max_words
        self.policy = policy or RetryPolicy(attempts=2, base_delay=1.0, max_delay=6.0)

    def research(self, query: ResearchQuery) -> ResearchResult:
        keywords = {word.lower() for word in query.text.split() if len(word) > 3}
        documents: list[RetrievedDocument] = []
        for feed_url in self.feeds:
            xml = self._fetch(feed_url)
            for entry in self._entries(xml):
                title = strip_html(entry.get("title", ""))
                summary = strip_html(entry.get("summary", ""))[: self.max_words]
                haystack = f"{title} {summary}".lower()
                if keywords and not any(word in haystack for word in keywords):
                    continue
                link = entry.get("link", feed_url)
                documents.append(
                    RetrievedDocument(
                        source_id=f"rss:{link}",
                        title=title or "untitled feed entry",
                        url=link,
                        publisher=_host(link) or feed_url,
                        text=summary,
                        summary=summary[:400],
                        license=SourceLicense.PERMITTED,
                        published_at=entry.get("published"),
                        permissively_licensed=True,
                        is_primary_source=True,
                    )
                )
                if len(documents) >= max(1, query.max_results):
                    break
            if len(documents) >= max(1, query.max_results):
                break
        return ResearchResult(query=query.text, documents=tuple(documents), provider=self.name)

    def _fetch(self, url: str) -> str:
        import requests

        def _get() -> str:
            try:
                response = requests.get(
                    url, headers={"User-Agent": self.user_agent}, timeout=self.timeout
                )
            except requests.RequestException as exc:
                raise TransientError(self.name, f"feed fetch failed: {exc}") from exc
            if response.status_code >= 400:
                raise TransientError(self.name, f"feed HTTP {response.status_code}")
            return response.text

        return run_with_retry(_get, self.policy, (TransientError,))

    @staticmethod
    def _entries(xml_text: str) -> list[dict[str, str]]:
        try:
            root = ElementTree.fromstring(xml_text)
        except ElementTree.ParseError:
            return []
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries: list[dict[str, str]] = []
        for item in root.findall(".//item"):
            entries.append(
                {
                    "title": item.findtext("title") or "",
                    "link": item.findtext("link") or "",
                    "summary": RSSResearchProvider._description(item),
                    "published": RSSResearchProvider._date(item.findtext("pubDate")),
                }
            )
        for item in root.findall(".//atom:entry", ns):
            link = item.find("atom:link", ns)
            entries.append(
                {
                    "title": item.findtext("atom:title", default="", namespaces=ns),
                    "link": link.attrib.get("href", "") if link is not None else "",
                    "summary": item.findtext("atom:summary", default="", namespaces=ns),
                    "published": item.findtext("atom:updated", default="", namespaces=ns),
                }
            )
        return entries

    @staticmethod
    def _description(item) -> str:
        """Feed descriptions may be plain text, CDATA-wrapped HTML, or nested XML.

        ``findtext`` returns "" when the description element contains child
        tags (common in the wild), so fall back to serialising the element's
        inner content and letting ``strip_html`` clean it up.
        """
        direct = item.findtext("description") or ""
        if direct.strip():
            return direct
        element = item.find("description")
        if element is None:
            return ""
        import xml.etree.ElementTree as ET

        return "".join(
            part for part in [element.text or "", *(ET.tostring(child, encoding="unicode") for child in element)]
        )

    @staticmethod
    def _date(value: str | None) -> str:
        if not value:
            return ""
        try:
            return parsedate_to_datetime(value).isoformat()
        except (TypeError, ValueError):
            return value


def _host(url: str) -> str:
    from urllib.parse import urlparse

    try:
        return urlparse(url).netloc
    except ValueError:
        return ""