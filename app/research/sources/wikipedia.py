"""Wikipedia research source.

Why Wikipedia first: the text is CC BY-SA 4.0, the API needs no key, and there is
no rate-limit key to leak - so it satisfies the zero-budget, zero-paid-API
constraint. Attribution is carried into the research bundle so it can be credited
in the video description.

Only facts are used downstream; the pipeline never paraphrases long passages.
"""

from __future__ import annotations

from urllib.parse import quote_plus, urlencode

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

_logger = get_logger("research.wikipedia")

WIKIPEDIA_LICENSE = SourceLicense.CC_BY_SA
ATTRIBUTION = "Text facts sourced from Wikipedia (CC BY-SA 4.0)"


@register(Capability.RESEARCH, "wikipedia", description="Wikipedia REST summary API (CC BY-SA, no key)")
class WikipediaResearchProvider(ResearchProvider):
    """Queries the free Wikipedia API. No credentials, no cost."""

    name = "wikipedia"

    def __init__(
        self,
        api_url: str = "https://en.wikipedia.org/w/api.php",
        *,
        user_agent: str = "youtube-ai-factory/0.1",
        timeout: float = 20.0,
        max_words: int = 1200,
        policy: RetryPolicy | None = None,
    ) -> None:
        self.api_url = api_url
        self.user_agent = user_agent
        self.timeout = timeout
        self.max_words = max_words
        self.policy = policy or RetryPolicy(attempts=3, base_delay=1.0, max_delay=8.0)

    def research(self, query: ResearchQuery) -> ResearchResult:
        titles = self._search(query)
        documents: list[RetrievedDocument] = []
        for title in titles[: max(1, query.max_results)]:
            page = self._fetch(title)
            if page is None:
                continue
            documents.append(page)
        return ResearchResult(
            query=query.text,
            documents=tuple(documents),
            provider=self.name,
            raw={"titles": titles},
        )

    # -- API plumbing ------------------------------------------------------- #
    def _get(self, params: dict[str, str]) -> dict:
        import requests

        url = f"{self.api_url}?{urlencode(params)}"
        try:
            response = requests.get(
                url,
                headers={"User-Agent": self.user_agent, "Accept": "application/json"},
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise TransientError(self.name, f"request failed: {exc}") from exc
        if response.status_code == 429:
            raise TransientError(self.name, "rate limited by Wikimedia")
        if response.status_code >= 400:
            raise TransientError(self.name, f"unexpected HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise TransientError(self.name, f"invalid JSON: {exc}") from exc

    def _search(self, query: ResearchQuery) -> list[str]:
        payload = run_with_retry(
            self._get,
            self.policy,
            (TransientError,),
            {
                "action": "query",
                "list": "search",
                "srsearch": query.text,
                "srlimit": str(max(1, query.max_results)),
                "format": "json",
                "formatversion": "2",
            },
        )
        hits = payload.get("query", {}).get("search", [])
        return [hit["title"] for hit in hits if hit.get("title")]

    def _fetch(self, title: str) -> RetrievedDocument | None:
        payload = run_with_retry(
            self._get,
            self.policy,
            (TransientError,),
            {
                "action": "query",
                "prop": "extracts|info",
                "inprop": "url",
                "exintro": "0",
                "explaintext": "1",
                "redirects": "1",
                "titles": title,
                "format": "json",
                "formatversion": "2",
            },
        )
        pages = payload.get("query", {}).get("pages", [])
        for page in pages:
            text = (page.get("extract") or "").strip()
            if not text or page.get("missing"):
                continue
            excerpt = " ".join(text.split()[: self.max_words])
            return RetrievedDocument(
                source_id=f"wikipedia:{page.get('pageid', title)}",
                title=page.get("title", title),
                url=page.get("fullurl") or f"https://en.wikipedia.org/wiki/{quote_plus(title)}",
                publisher="Wikipedia",
                text=excerpt,
                summary=" ".join(excerpt.split()[:60]),
                license=WIKIPEDIA_LICENSE,
                permissively_licensed=True,
                is_primary_source=False,
            )
        return None


@register(Capability.RESEARCH, "wikipedia+mock", description="Wikipedia with offline mock fallback")
def build_wikipedia_with_fallback() -> ResearchProvider:
    """Composite provider: try the live API, degrade to the mock on failure."""
    from app.research.sources.mock import MockResearchProvider

    return FallbackResearchProvider(primary=WikipediaResearchProvider(), fallback=MockResearchProvider())


class FallbackResearchProvider(ResearchProvider):
    """Explicit degradation chain; records which source actually answered."""

    name = "fallback"

    def __init__(self, primary: ResearchProvider, fallback: ResearchProvider) -> None:
        self.primary = primary
        self.fallback = fallback

    def research(self, query: ResearchQuery) -> ResearchResult:
        try:
            result = self.primary.research(query)
            if result.documents:
                return result
            _logger.warning("primary research provider returned nothing", extra={"primary": self.primary.name})
        except Exception as exc:  # noqa: BLE001 - fallback is the point
            _logger.warning(
                "primary research provider failed, falling back",
                extra={"primary": self.primary.name, "error": str(exc)},
            )
        return self.fallback.research(query)