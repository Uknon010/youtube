"""Research source providers.

Importing this package registers every research backend with the registry.
"""

from __future__ import annotations

from app.research.sources.mock import MockResearchProvider
from app.research.sources.rss import RSSResearchProvider
from app.research.sources.wikipedia import (
    FallbackResearchProvider,
    WikipediaResearchProvider,
)

__all__ = [
    "FallbackResearchProvider",
    "MockResearchProvider",
    "RSSResearchProvider",
    "WikipediaResearchProvider",
]