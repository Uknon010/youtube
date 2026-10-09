"""Research stage logic: turn a selected topic into a cited fact base.

Responsibilities kept deliberately small:

1. ask the configured provider for documents about the topic,
2. enforce the licence gate (drop non-permissive sources, never read them),
3. extract a deduplicated fact pool,
4. persist the bundle + raw documents so the run is auditable.

The original-content rule is enforced here: only short facts and summaries are
kept, and the service records how it will be attributed.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.core.config import Config
from app.core.enums import Capability, SourceLicense
from app.core.ids import utcnow_iso
from app.core.logging import get_logger
from app.core.paths import Paths
from app.core.providers.base import ResearchProvider, ResearchQuery, RetrievedDocument
from app.core.providers.registry import get_typed
from app.core.types import ResearchBundle, ResearchSource

_logger = get_logger("research.service")

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_MIN_FACT_CHARS = 24
_MAX_FACT_CHARS = 220
_STOPWORDS = frozenset(
    """the a an and or of to in on for with is are was were be been being this that those these
    it its as at by from we you they our their there here what which who when how why can could
    may might will would should about into over under more most other some such no not only own same
    so than too very just also has have had do does did""".split()
)


class ResearchService:
    """Facade over the research provider that produces a :class:`ResearchBundle`."""

    def __init__(self, provider: ResearchProvider, config: Config) -> None:
        self.provider = provider
        self.config = config

    def gather(
        self, topic: str, *, max_sources: int | None = None, job_id: str = ""
    ) -> ResearchBundle:
        """Research ``topic`` and return a licence-checked fact base.

        ``job_id`` triggers a per-job audit copy of the research artifacts
        under ``data/research/<job_id>/``. Without it, only the shared
        topic-slug cache is written - which a second job on the same topic
        would overwrite, destroying the first job's evidence.
        """
        query = ResearchQuery(
            text=topic,
            max_results=max_sources or self.config.research.max_sources,
            include_full_text=True,
        )
        result = self.provider.research(query)

        allowed = [doc for doc in result.documents if self._is_usable(doc)]
        rejected = len(result.documents) - len(allowed)
        if rejected:
            _logger.warning(
                "dropped non-permissive sources",
                extra={"rejected": rejected, "topic": topic},
            )

        sources = tuple(self._to_source(doc, index) for index, doc in enumerate(allowed))
        facts = _extract_facts(allowed, limit=24)
        provenance = _corroborate(facts, allowed)

        corroborated = sum(1 for item in provenance if item.corroborated)
        gaps = () if sources else ("no permitted source returned; script must rely on general knowledge",)
        bundle = ResearchBundle(
            topic=topic,
            sources=sources,
            provider=result.provider,
            retrieved_at=utcnow_iso(),
            notes=(
                "Facts only. Source text is reference material and must not be "
                "republished, paraphrased at length, or used as footage."
            ),
            gaps=gaps,
            fact_provenance=provenance,
        )
        _logger.info(
            "fact corroboration",
            extra={
                "topic": topic,
                "facts": len(facts),
                "corroborated": corroborated,
                "single_source": len(facts) - corroborated,
            },
        )
        _logger.info(
            "research complete",
            extra={
                "topic": topic,
                "sources": len(sources),
                "facts": len(facts),
                "provider": result.provider,
                "all_licensed": bundle.all_licensed,
            },
        )
        _logger.debug("fact pool", extra={"facts": list(facts)[:8]})
        bundle = bundle.model_copy(update={})
        self._persist(bundle, allowed, facts, job_id=job_id)
        return bundle

    # -- internals ---------------------------------------------------------- #
    def _is_usable(self, doc: RetrievedDocument) -> bool:
        if not doc.text.strip() and not doc.summary.strip():
            return False
        if not self.config.research.require_permissive_license:
            return True
        forbidden = {
            SourceLicense.CC_BY_NC,
            SourceLicense.CC_BY_ND,
            SourceLicense.UNKNOWN,
        }
        if doc.license in forbidden and not doc.permissively_licensed:
            return False
        return doc.permissively_licensed or doc.license in {
            SourceLicense.PUBLIC_DOMAIN,
            SourceLicense.CC0,
            SourceLicense.CC_BY,
            SourceLicense.CC_BY_SA,
            SourceLicense.PERMITTED,
            SourceLicense.STANDARD_YOUTUBE,
        }

    @staticmethod
    def _to_source(doc: RetrievedDocument, index: int) -> ResearchSource:
        facts = _extract_facts([doc], limit=6)
        return ResearchSource(
            source_id=doc.source_id or f"src-{index + 1}",
            title=doc.title or f"source {index + 1}",
            url=doc.url,
            publisher=doc.publisher,
            license=doc.license,
            published_at=doc.published_at,
            summary=doc.summary or doc.text[:240],
            key_facts=facts,
            excerpt=" ".join(doc.text.split()[:80]),
            word_count=len(doc.text.split()),
            permissively_licensed=doc.permissively_licensed,
        )

    def _persist(
        self,
        bundle: ResearchBundle,
        documents: list[RetrievedDocument],
        facts: tuple[str, ...],
        *,
        job_id: str = "",
    ) -> None:
        """Write research artifacts: topic-slug cache + per-job audit copy."""
        paths: Paths = self.config.paths
        target_dir = paths.research / _slug(bundle.topic)
        self._write_research_dir(target_dir, bundle, documents, facts)
        if job_id:
            job_dir = paths.research / job_id
            self._write_research_dir(job_dir, bundle, documents, facts)

    def _write_research_dir(
        self,
        target_dir: Path,
        bundle: ResearchBundle,
        documents: list[RetrievedDocument],
        facts: tuple[str, ...],
    ) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)

        import json

        (target_dir / "bundle.json").write_text(
            json.dumps(bundle.to_dict(), indent=2, default=str), encoding="utf-8"
        )
        raw_payload = [
            {
                "source_id": doc.source_id,
                "title": doc.title,
                "url": doc.url,
                "publisher": doc.publisher,
                "license": doc.license.value,
                "text": doc.text,
            }
            for doc in documents
        ]
        (target_dir / "raw_documents.json").write_text(
            json.dumps(raw_payload, indent=2, default=str), encoding="utf-8"
        )
        (target_dir / "facts.txt").write_text("\n".join(facts) + "\n", encoding="utf-8")
        import json as _json

        (target_dir / "citations.json").write_text(
            _json.dumps([item.to_dict() for item in bundle.fact_provenance], indent=2),
            encoding="utf-8",
        )
        _logger.debug("research persisted", extra={"dir": str(target_dir), "facts": len(facts)})


_CORROBORATION_TOKEN_OVERLAP = 0.45


def _corroborate(facts: tuple[str, ...], documents: list[RetrievedDocument]) -> tuple:
    """Match every fact back to the sources that contain it.

    A fact is *from* one source by construction; the question is whether any
    *other* independent source says the same thing. Match on distinctive-token
    overlap (stopworded), which is deliberately conservative: vague one-word
    "facts" will not corroborate, and that is the correct failure mode.
    """
    from app.core.types import FactProvenance

    corpus: list[tuple[str, frozenset[str]]] = []
    for doc in documents:
        tokens = frozenset(
            word
            for word in re.findall(r"[a-z0-9']+", (doc.summary + " " + doc.text).lower())
            if len(word) > 3 and word not in _STOPWORDS
        )
        corpus.append((doc.source_id, tokens))

    provenance: list[FactProvenance] = []
    for fact in facts:
        fact_tokens = frozenset(
            word
            for word in re.findall(r"[a-z0-9']+", fact.lower())
            if len(word) > 3 and word not in _STOPWORDS
        )
        backers: list[str] = []
        if fact_tokens:
            for source_id, tokens in corpus:
                overlap = len(fact_tokens & tokens) / len(fact_tokens)
                if overlap >= _CORROBORATION_TOKEN_OVERLAP:
                    backers.append(source_id)
        provenance.append(
            FactProvenance(
                fact=fact,
                source_ids=tuple(dict.fromkeys(backers)),
                corroborated=len(set(backers)) >= 2,
            )
        )
    return tuple(provenance)


def _extract_facts(documents: list[RetrievedDocument], *, limit: int) -> tuple[str, ...]:
    """Pick short, information-dense sentences as candidate facts."""
    seen: set[str] = set()
    facts: list[str] = []
    for doc in documents:
        text = doc.summary if doc.summary else doc.text
        for sentence in _SENTENCE_RE.split(text):
            cleaned = " ".join(sentence.split()).strip(" -*\t")
            if not (_MIN_FACT_CHARS <= len(cleaned) <= _MAX_FACT_CHARS):
                continue
            words = {word.lower().strip(".,;:()") for word in cleaned.split()}
            informative = [word for word in words if word and word not in _STOPWORDS]
            if len(informative) < 5:
                continue
            key = _normalise(cleaned)
            if key in seen:
                continue
            seen.add(key)
            facts.append(cleaned)
            if len(facts) >= limit:
                return tuple(facts)
    return tuple(facts)


def _normalise(text: str) -> str:
    return " ".join(sorted({word.lower().strip(".,;:()") for word in text.split()}))[:200]


def _slug(text: str) -> str:
    from app.core.ids import slugify

    return slugify(text)


def build_research_service(config: Config) -> ResearchService:
    """Resolve the configured research provider and wrap it in a service."""
    provider_name = config.providers.research
    provider = get_typed(Capability.RESEARCH, provider_name, ResearchProvider)
    if provider_name in {"wikipedia", "rss"}:
        provider = _configure_research(provider, config)
    return ResearchService(provider=provider, config=config)


def _configure_research(provider: ResearchProvider, config: Config) -> ResearchProvider:
    """Apply config values onto a source that supports keyword configuration."""
    if hasattr(provider, "user_agent") and config.research.user_agent:
        provider.user_agent = config.research.user_agent  # type: ignore[attr-defined]
    if hasattr(provider, "max_words") and config.research.max_words_per_source:
        provider.max_words = config.research.max_words_per_source  # type: ignore[attr-defined]
    return provider


def research_source_paths(config: Config, topic: str) -> Path:
    return config.paths.research / _slug(topic)


__all__ = [
    "ResearchService",
    "build_research_service",
    "research_source_paths",
    "ResearchProvider",
    "ResearchQuery",
]