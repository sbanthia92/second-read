"""The review cache through the whole pipeline (#13): what a report says it reused,
cached searches outside the search budget, and bypassing the cache."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from secondread.agents.copyedit import TAG_EDIT, CopyEditAgent
from secondread.agents.factcheck import FactCheckAgent
from secondread.contracts import AgentName, Document, Profile, Report, SearchResult, Verdict
from secondread.mcp_local.demo import demo_registry
from secondread.orchestrator import AgentRegistry
from secondread.orchestrator.authwatch import AuthWatch, WatchedSearch
from secondread.pipeline import run_review
from secondread.providers.cache import (
    CachedEdits,
    CachingFetcher,
    CachingSearchClient,
    ResultCache,
    VerdictCache,
    cache_hits,
)
from secondread.registry import without_review_cache
from secondread.report import render_markdown
from secondread.testing.fakes import FakeFetcher, FakeLLM, FakeSearch

POINTS = "Liverpool won the 2019-20 Premier League with 99 points."
TEXT = f"{POINTS} Their pressing game was a joy to watch all season. Fans still talk about it."
PL_URL = "https://www.premierleague.com/tables?season=2019-20"
PL_TEXT = "Premier League final table 2019-20. Liverpool: played 38, won 32, points 99."
QUERY = "Liverpool 2019-20 Premier League points"


def _llm() -> FakeLLM:
    scripted: dict[str, Any] = {
        TAG_EDIT: {"edits": []},
        "factcheck.retry": {"queries": []},
        "factcheck.queries": {"queries": [QUERY]},
        "factcheck.assess": {
            "sources": [
                {
                    "url": PL_URL,
                    "stance": "supports",
                    "quote": "Liverpool: played 38, won 32, points 99.",
                    "is_primary": True,
                }
            ],
            "next_step": "stop",
        },
        "factcheck.judge": {
            "verdict": "verified",
            "confidence": 0.95,
            "explanation": "ok",
            "citations": [{"url": PL_URL, "shows": "99 points"}],
        },
    }
    return FakeLLM(scripted)


def _registry(tmp_path: Path, llm: FakeLLM, inner_search: FakeSearch) -> AgentRegistry:
    registry = demo_registry(delay=0.0)
    registry.llm = llm
    registry.search = CachingSearchClient(inner_search, tmp_path / "search", provider="fake")
    registry.fetcher = CachingFetcher(
        FakeFetcher(dict({PL_URL: PL_TEXT}.items())), tmp_path / "pages"
    )
    registry.register(FactCheckAgent(verdict_cache=VerdictCache(tmp_path / "verdicts")))
    return registry


def _search() -> FakeSearch:
    return FakeSearch({"liverpool": [SearchResult(url=PL_URL, title="Table", rank=1)]})


async def _review(registry: AgentRegistry) -> tuple[Document, Report]:
    doc = Document.from_text(TEXT)
    report = await run_review(doc, Profile.OPINION, lambda _e: None, registry=registry)
    return doc, report


def _verdict(report: Report) -> Verdict:
    [entry] = [e for e in report.ledger.entries.values() if e.claim.text == POINTS]
    return entry.verdict


async def test_a_re_review_reuses_the_verdict_and_says_so(tmp_path: Path):
    inner = _search()
    first_llm = _llm()
    _, first = await _review(_registry(tmp_path, first_llm, inner))
    assert _verdict(first) is Verdict.VERIFIED
    assert first.cache is None  # nothing reused, no footer line
    assert "Reused from recent reviews" not in render_markdown(first)

    second_llm = _llm()
    doc, second = await _review(_registry(tmp_path, second_llm, inner))
    assert _verdict(second) is Verdict.VERIFIED
    assert not [c for c in second_llm.calls if c.tag.startswith("factcheck.")]
    assert inner.queries == [QUERY]  # only the first review searched
    assert second.cache is not None
    assert second.cache.reused_verdicts == 1
    assert second.cache.checked_claims == 0
    markdown = render_markdown(second, doc)
    assert markdown.rstrip().endswith(
        "*Reused from recent reviews: 1 verdict, 0 searches, 0 pages; 0 claims checked again.*"
    )
    assert second.model_dump(mode="json")["cache"]["reused_verdicts"] == 1


async def test_an_edited_draft_pays_only_for_what_changed(tmp_path: Path):
    def registry(llm: FakeLLM) -> AgentRegistry:
        built = _registry(tmp_path, llm, _search())
        built.register(CopyEditAgent(edit_cache=ResultCache(edits, CachedEdits, label="edits")))
        return built

    edits = tmp_path / "edits"
    intro = "I grew up watching this club."
    first = Document.from_text(f"{intro}\n\n{TEXT}")
    await run_review(first, Profile.OPINION, lambda _e: None, registry=registry(_llm()))

    llm = _llm()
    edited = Document.from_text(f"{intro} So did my father.\n\n{TEXT}")
    report = await run_review(edited, Profile.OPINION, lambda _e: None, registry=registry(llm))

    assert not [c for c in llm.calls if c.tag.startswith("factcheck.")]
    [call] = [c for c in llm.calls if c.tag == TAG_EDIT]
    listed = call.messages[-1].content.split("<<<BEGIN PASSAGES", 1)[1]
    assert "So did my father." in listed and POINTS not in listed
    assert report.cache is not None
    assert (report.cache.reused_verdicts, report.cache.reused_passages) == (1, 1)


async def test_cached_searches_do_not_count_toward_the_search_budget(tmp_path: Path):
    inner = _search()
    # An earlier review stored the search and the page, but no verdict.
    registry = _registry(tmp_path, _llm(), inner)
    await registry.search.search(QUERY, k=5)
    await registry.fetcher.fetch(PL_URL)
    registry.register(FactCheckAgent())  # verdict cache off: research runs

    _, report = await _review(registry)

    assert _verdict(report) is Verdict.VERIFIED
    assert inner.queries == [QUERY]  # the provider was not asked again
    assert report.usage.search_calls == 0
    assert report.cache is not None
    assert report.cache.cached_searches == 1
    assert report.cache.cached_pages == 1
    assert report.cache.checked_claims == 1


async def test_bypassing_the_cache_checks_everything_afresh(tmp_path: Path):
    inner = _search()
    await _review(_registry(tmp_path, _llm(), inner))

    llm = _llm()
    bypassed = without_review_cache(_registry(tmp_path, llm, inner))
    assert isinstance(bypassed.search, FakeSearch)
    assert isinstance(bypassed.fetcher, FakeFetcher)
    factcheck = bypassed.get(AgentName.FACTCHECK)
    assert isinstance(factcheck, FactCheckAgent) and factcheck.verdict_cache is None
    _, report = await _review(bypassed)

    assert report.cache is None
    assert [c.tag for c in llm.calls if c.tag.startswith("factcheck.")]
    assert inner.queries == [QUERY, QUERY]
    assert report.usage.search_calls == 1


def test_wrappers_forward_peek_and_hits(tmp_path: Path):
    client = CachingSearchClient(_search(), tmp_path, provider="fake")
    watched = WatchedSearch(client, AuthWatch())
    assert watched.peek(QUERY) is None
    assert cache_hits(watched) == 0
    assert cache_hits(object()) == 0
