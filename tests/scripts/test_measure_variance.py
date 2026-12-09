"""The variance measurement script, offline on fakes."""

from __future__ import annotations

from scripts.measure_variance import (
    ClaimResult,
    FrozenFetcher,
    FrozenSearch,
    Measurement,
    Providers,
    Spend,
    pair_disagreement,
    rate,
    render_markdown,
    search_sets,
    summary,
)
from secondread.agents.factcheck import FactCheckAgent
from secondread.contracts import FetchedPage, FetchError, SearchResult
from secondread.testing.fakes import FakeFetcher, FakeLLM, FakeSearch
from tests.agents.factcheck.test_agent import NO_NEW_QUERY, assess, hit, judge, src

BBC = "https://www.bbc.com/sport/football/53000000"
CLAIM = "Liverpool won the 2019-20 Premier League with 99 points."
BBC_TEXT = f"{CLAIM} Manchester City finished second."


def _providers(judge_replies: list[object]) -> tuple[Providers, FakeSearch, FakeFetcher]:
    llm = FakeLLM(
        {
            "factcheck.retry": NO_NEW_QUERY,
            "factcheck.queries": {"queries": ["liverpool 99 points"]},
            "factcheck.assess": assess(src(BBC, "supports", CLAIM)),
            "factcheck.judge": judge_replies,
        }
    )
    search = FakeSearch(default=[hit(BBC)])
    fetcher = FakeFetcher({BBC: BBC_TEXT})
    return (
        Providers(llm=llm, search=search, fetcher=fetcher, agent=FactCheckAgent()),
        search,
        fetcher,
    )


def test_pairwise_disagreement() -> None:
    assert pair_disagreement(["a", "a", "a"]) == (0, 3)
    assert pair_disagreement(["a", "a", "b"]) == (2, 3)
    assert pair_disagreement(["a"]) == (0, 0)
    results = [
        ClaimResult("true", "x", model_verdicts=["verified"] * 3),
        ClaimResult("true", "y", model_verdicts=["verified", "verified", "unsupported"]),
    ]
    assert rate(results, lambda r: r.model_verdicts) == 2 / 6
    assert rate([], lambda r: r.model_verdicts) == 0.0


def test_search_sets_ignore_order() -> None:
    result = ClaimResult("true", "x", search_urls=[["a", "b"], ["b", "a"], ["a", "c"]])
    assert len(set(search_sets(result))) == 2


async def test_frozen_search_and_fetch_replay_after_the_first_call() -> None:
    inner_search = FakeSearch(default=[hit(BBC)])
    store: dict[str, list[SearchResult]] = {}
    for _ in range(3):
        frozen = FrozenSearch(inner_search, store)
        assert [r.url for r in await frozen.search("q", k=5)] == [BBC]
    assert inner_search.queries == ["q"]

    inner_fetch = FakeFetcher({BBC: BBC_TEXT})
    pages: dict[str, FetchedPage | str] = {}
    for _ in range(2):
        page = await FrozenFetcher(inner_fetch, pages).fetch(BBC)
        assert page.text == BBC_TEXT
    assert inner_fetch.fetched == [BBC]
    missing = FrozenFetcher(inner_fetch, pages)
    for _ in range(2):
        try:
            await missing.fetch("https://gone.example.com/")
        except FetchError:
            pass
        else:
            raise AssertionError("expected FetchError")
    assert missing.live_calls == 1


async def test_measurement_separates_frozen_and_live_runs() -> None:
    # The judge flips once in the frozen runs: model variance, same evidence.
    replies = [judge("verified"), judge("unsupported", 0.4), judge("verified")]
    providers, search, fetcher = _providers(replies + [judge("verified")] * 3)
    measurement = Measurement(providers, repeats=3, max_cost=10.0)
    [result] = await measurement.all([("true", CLAIM)], concurrency=1)

    assert result.search_urls == [[BBC]] * 3
    assert result.model_verdicts == ["verified", "unsupported", "verified"]
    assert result.live_verdicts == ["verified"] * 3
    # 3 raw searches, 1 for all frozen runs, 1 per live run.
    assert len(search.queries) == 3 + 1 + 3
    assert fetcher.fetched.count(BBC) == 1 + 3
    assert measurement.spend.search_calls == 7
    assert measurement.spend.skipped_runs == 0

    data = summary([result], measurement.spend, model="fake")
    assert data["model_disagreement"] == 2 / 3
    assert data["live_disagreement"] == 0.0
    assert data["search_disagreement"] == 0.0
    assert data["model_flipped"] == [CLAIM]
    report = render_markdown([result], data)
    assert "| Model: frozen search, verdict differs | 67% |" in report
    assert CLAIM in report


async def test_cost_cap_stops_new_runs() -> None:
    providers, _search, _fetcher = _providers([judge("verified")])
    measurement = Measurement(providers, repeats=2, max_cost=0.0)
    [result] = await measurement.all([("true", CLAIM)], concurrency=1)
    assert result.model_verdicts == [] and result.live_verdicts == []
    assert measurement.spend.skipped_runs == 4
    assert isinstance(measurement.spend, Spend)


def test_errors_are_left_out_of_the_rates() -> None:
    result = ClaimResult(
        "true", "x", model_verdicts=["verified", "error", "verified"], live_verdicts=["error"] * 3
    )
    assert pair_disagreement(result.model_verdicts) == (0, 1)
    data = summary([result], Spend(), model="fake")
    assert data["model_disagreement"] == 0.0
    assert data["errored_runs"] == 4
    assert "provider error (left out of the rates): 4 fact-check" in render_markdown([result], data)
