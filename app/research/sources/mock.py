"""Deterministic offline research source.

Phase 1 cannot and should not hit the network, but the research *contract* must
still be exercised. This provider synthesises plausible, clearly-labelled
documents from the query so downstream stages (script, storyboard, captions,
quality) are tested against real document shapes.
"""

from __future__ import annotations

from app.core.enums import Capability, SourceLicense
from app.core.ids import stable_hash
from app.core.providers.base import (
    ResearchProvider,
    ResearchQuery,
    ResearchResult,
    RetrievedDocument,
)
from app.core.providers.registry import register

# Fact templates keep the mock useful: they are phrased as *facts to verify*, so
# the script stage must still cite only what it can attribute.
_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("{topic} overview", "A concise introduction to {topic} covering its definition, scope and why it matters today."),
    ("How {topic} works", "{topic} is implemented as a sequence of well-understood steps; the trade-offs are documented in the open literature."),
    ("{topic} limitations", "Known limitations of {topic} include compute cost, latency and uneven quality on edge cases."),
    ("{topic} recent developments", "Recent public releases in the {topic} ecosystem have shifted the practical guidance for small teams."),
    ("{topic} measurable impact", "Practitioners report measurable changes in throughput and quality when adopting current {topic} practice."),
    ("{topic} tooling landscape", "Open-source tooling around {topic} is abundant; local-first pipelines remain the lowest-cost starting point."),
)


@register(Capability.RESEARCH, "mock", description="Offline deterministic research (no network)")
class MockResearchProvider(ResearchProvider):
    """Synthesises documents locally. Never used for real production content."""

    name = "mock"

    def __init__(self, document_count: int = 4) -> None:
        self.document_count = document_count

    def research(self, query: ResearchQuery) -> ResearchResult:
        topic = query.text.strip()
        count = max(1, min(query.max_results or self.document_count, len(_TEMPLATES)))
        documents: list[RetrievedDocument] = []
        for index, (title_tpl, body_tpl) in enumerate(_TEMPLATES[:count]):
            seed = stable_hash(topic, index)
            documents.append(
                RetrievedDocument(
                    source_id=f"mock-{index + 1}",
                    title=title_tpl.format(topic=topic),
                    url=f"mock://research/{index + 1}?topic={topic.replace(' ', '+')}",
                    publisher="mock-reference-corpus",
                    text=body_tpl.format(topic=topic),
                    summary=body_tpl.format(topic=topic),
                    license=SourceLicense.PERMITTED,
                    published_at=f"20{20 + seed % 5}-0{1 + seed % 9}-1{seed % 9}",
                    permissively_licensed=True,
                    is_primary_source=index == 0,
                )
            )
        return ResearchResult(
            query=query.text,
            documents=tuple(documents),
            provider=self.name,
            suggestions=("verify each fact against a primary source", "add a concrete example"),
        )