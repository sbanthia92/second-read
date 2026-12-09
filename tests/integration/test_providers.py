"""Real search, fetch and failure paths (tests 6-10 of issue #51)."""

from __future__ import annotations

import pytest

from secondread.contracts import AuthError, Document, Profile, Report, ResearchAction, Verdict
from secondread.pipeline import run_review
from secondread.providers.fetch import HttpFetcher
from secondread.providers.search import make_search_client
from secondread.providers.search.tavily import TavilySearch
from secondread.registry import aclose_registry, build_registry, resolve_env_config
from tests.integration import fixtures as fx
from tests.integration.helpers import (
    ANTHROPIC_KEY,
    BUDGET,
    COST,
    STRONG_MODEL_ENV,
    TAVILY_KEY,
    describe,
    entries_in,
    ignore_progress,
    require,
    review,
    review_env,
)

pytestmark = pytest.mark.integration

SEARCH_PROVIDER_ENV = "SECONDREAD_SEARCH_PROVIDER"
STABLE_PAGE = "https://en.wikipedia.org/wiki/Eiffel_Tower"


def _assert_verified_with_source(doc: Document, report: Report) -> None:
    entries = entries_in(report, doc, fx.TRUE_CLAIM)
    verified = [e for e in entries if e.verdict is Verdict.VERIFIED and e.verdict_evidence]
    assert verified, describe(report)


async def test_06_tavily_search_path_works() -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY), **{SEARCH_PROVIDER_ENV: "tavily"})
    # Never put `env` inside an assert: pytest would print it, keys included.
    provider = resolve_env_config(env).search_provider
    assert provider == "tavily"
    async with make_search_client("tavily", env[TAVILY_KEY]) as client:
        results = await client.search("Eiffel Tower completed 1889", k=3)
    assert results and all(r.url.startswith("https://") for r in results)
    doc, report = await review(fx.TRUE_CLAIM, Profile.OPINION, env, label="true claim")
    assert report.usage.search_calls > 0, describe(report)
    _assert_verified_with_source(doc, report)


async def test_07_anthropic_search_fallback_works() -> None:
    env = review_env(require(ANTHROPIC_KEY), **{TAVILY_KEY: None, SEARCH_PROVIDER_ENV: None})
    # Never put `env` inside an assert: pytest would print it, keys included.
    provider = resolve_env_config(env).search_provider
    assert provider == "anthropic"
    doc, report = await review(
        fx.TRUE_CLAIM, Profile.OPINION, env, label="true claim (anthropic search)"
    )
    assert report.usage.search_calls > 0, describe(report)
    _assert_verified_with_source(doc, report)


async def test_08a_rejected_search_key_is_a_clear_error() -> None:
    """A rejected key fails the review loudly (by design, see ``authwatch``)."""
    env = review_env(
        require(ANTHROPIC_KEY),
        **{TAVILY_KEY: fx.BAD_TAVILY_KEY, SEARCH_PROVIDER_ENV: "tavily"},
    )
    with pytest.raises(AuthError) as caught:
        # cache=False: test 1's good review has the same cache key.
        await review(fx.TRUE_CLAIM, Profile.OPINION, env, label="bad search key", cache=False)
    message = str(caught.value)
    assert "tavily" in message.lower()
    assert fx.BAD_TAVILY_KEY not in message


async def test_08b_search_outage_gives_an_incomplete_review_with_a_reason() -> None:
    """Search that cannot be reached degrades the review instead of passing it."""
    env = review_env(require(ANTHROPIC_KEY))
    unreachable = TavilySearch("unused-key", base_url="http://127.0.0.1:9/search")
    registry = build_registry(
        llm_provider="anthropic",
        llm_api_key=env[ANTHROPIC_KEY],
        search=unreachable,
        models={"strong": env[STRONG_MODEL_ENV]},
    )
    doc = Document.from_text(fx.TRUE_CLAIM)
    try:
        report = await run_review(
            doc, Profile.OPINION, ignore_progress, registry=registry, budget=BUDGET
        )
    finally:
        await aclose_registry(registry)
    COST.record("search outage", report.usage)
    assert not report.verdict_line.startswith(("Ready", "Nearly ready")), describe(report)
    assert report.notes, describe(report)
    assert not any(e.verdict is Verdict.VERIFIED for e in report.ledger.entries.values()), describe(
        report
    )


async def test_09_fetcher_opens_a_real_page_and_the_review_cites_it() -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY))
    async with HttpFetcher() as fetcher:
        page = await fetcher.fetch(STABLE_PAGE)
    assert page.status == 200
    assert page.title
    assert len(page.text) > 500

    doc, report = await review(fx.TRUE_CLAIM, Profile.OPINION, env, label="true claim")
    entries = entries_in(report, doc, fx.TRUE_CLAIM)
    fetched = {
        url
        for e in entries
        for step in e.research_trail
        if step.action is ResearchAction.FETCH_PAGE and step.evidence_urls
        for url in (step.input, *step.evidence_urls)
    }
    cited = {ev.url for e in entries for ev in e.verdict_evidence}
    assert fetched & cited, describe(report)


@pytest.mark.skip(reason="TODO(#50): enable once PR #50 (SECONDREAD_SEARCH_PROXY) merges")
async def test_10_search_proxy_off_and_on_fetcher_never_proxied() -> None:
    """With SECONDREAD_SEARCH_PROXY unset, search goes direct; set, search uses
    the proxy; the page fetcher never does. Needs the setting from PR #50."""
