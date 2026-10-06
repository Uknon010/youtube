"""Research stage: permitted-source discovery and fact extraction."""

from __future__ import annotations

from app.research.service import ResearchService, build_research_service
from app.research.sources.mock import MockResearchProvider
from app.research.sources.rss import RSSResearchProvider
from app.research.sources.wikipedia import WikipediaResearchProvider

__all__ = [
    "MockResearchProvider",
    "RSSResearchProvider",
    "ResearchService",
    "WikipediaResearchProvider",
    "build_research_service",
]