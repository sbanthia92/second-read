"""Offline tests for reusing extraction results across reviews of the same text."""

from __future__ import annotations

import stat
from pathlib import Path

from secondread.agents.extractor.cache import REUSED_NOTE, CachingExtractor, cache_key
from secondread.contracts import (
    AddClaim,
    AgentResult,
    ClaimType,
    Document,
    Profile,
    ReviewContext,
    Usage,
)
from secondread.testing.fakes import OPINION_DOC, claim_for, make_context


class CountingExtractor:
    """Returns one claim per call and counts calls."""

    name = "extractor"

    def __init__(self, *, error: str | None = None) -> None:
        self.calls = 0
        self.error = error

    async def run(self, ctx: ReviewContext) -> AgentResult:
        self.calls += 1
        claim = claim_for(
            ctx.document, "simply not true", ClaimType.FACTUAL, 0.5, id=f"claim_{self.calls}"
        )
        return AgentResult(
            agent=self.name,
            ledger_updates=[AddClaim(claim=claim)],
            usage=Usage(input_tokens=100, output_tokens=10, llm_calls=1),
            error=self.error,
        )


def _entries(directory: Path) -> list[Path]:
    return list(directory.glob("*.json"))


def _ids(result: AgentResult) -> list[str]:
    return [u.claim.id for u in result.ledger_updates if isinstance(u, AddClaim)]


async def test_same_text_reuses_the_first_extraction(tmp_path: Path) -> None:
    inner = CountingExtractor()
    cache = CachingExtractor(inner, tmp_path / "cache")
    first = await cache.run(make_context(OPINION_DOC))
    second = await cache.run(make_context(OPINION_DOC))
    assert inner.calls == 1
    assert _ids(second) == _ids(first) == ["claim_1"]
    # A reused result costs nothing and says it was reused (no document text).
    assert second.usage == Usage()
    assert REUSED_NOTE in second.notes
    assert cache.name == "extractor"


async def test_different_text_or_profile_extracts_again(tmp_path: Path) -> None:
    inner = CountingExtractor()
    cache = CachingExtractor(inner, tmp_path)
    await cache.run(make_context(OPINION_DOC))
    edited = Document.from_text(OPINION_DOC.text + " One more sentence.")
    await cache.run(make_context(edited))
    await cache.run(make_context(OPINION_DOC, profile=Profile.DESIGN_DOC))
    assert inner.calls == 3
    assert cache_key("opinion", "a") != cache_key("opinion", "b")
    assert cache_key("opinion", "a") != cache_key("design_doc", "a")


async def test_failed_extraction_is_not_stored(tmp_path: Path) -> None:
    inner = CountingExtractor(error="extractor timed out")
    cache = CachingExtractor(inner, tmp_path)
    await cache.run(make_context(OPINION_DOC))
    await cache.run(make_context(OPINION_DOC))
    assert inner.calls == 2
    assert not _entries(tmp_path)


async def test_entries_are_owner_only_and_named_by_hash(tmp_path: Path) -> None:
    cache = CachingExtractor(CountingExtractor(), tmp_path)
    await cache.run(make_context(OPINION_DOC))
    [entry] = _entries(tmp_path)
    assert stat.S_IMODE(entry.stat().st_mode) == 0o600
    assert entry.stem == cache_key(str(Profile.OPINION), OPINION_DOC.text)
    assert "simply" not in entry.name


async def test_unreadable_entry_is_ignored(tmp_path: Path) -> None:
    inner = CountingExtractor()
    cache = CachingExtractor(inner, tmp_path)
    (tmp_path / f"{cache_key(str(Profile.OPINION), OPINION_DOC.text)}.json").write_text("{bad")
    result = await cache.run(make_context(OPINION_DOC))
    assert inner.calls == 1 and _ids(result) == ["claim_1"]
