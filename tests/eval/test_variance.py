"""Offline tests for the run-to-run variance tools."""

from __future__ import annotations

from pathlib import Path

from eval.cli import main
from eval.dataset import load_dataset
from eval.fake_pipeline import builtin_pipelines
from eval.harness import run_eval
from eval.variance import (
    ReplayFetcher,
    ReplaySearch,
    agreement,
    render_variance,
    run_agreement,
    run_variance,
)
from secondread.contracts import FetchedPage, FetchError, SearchResult
from secondread.testing.fakes import FakeFetcher, FakeLLM, FakeSearch

HARD = [d for d in load_dataset() if 31 <= int(d.id[:2]) <= 40]
URL = "https://stats.example.org/table"


def _hit(url: str = URL) -> SearchResult:
    return SearchResult(url=url, title="Table", snippet="", rank=1)


def test_agreement_counts_shared_keys_only() -> None:
    assert agreement(
        {"a": "wrong", "b": "verified", "c": "x"}, {"a": "wrong", "b": "unsupported"}
    ) == (
        1,
        2,
    )
    assert agreement({}, {"a": "x"}) == (0, 0)


async def test_replay_search_serves_the_record_and_counts_misses() -> None:
    live = FakeSearch(default=[_hit("https://live.example.org")])
    replay = ReplaySearch({("q", 5): [_hit()]}, live)
    assert [r.url for r in await replay.search("q")] == [URL]
    assert [r.url for r in await replay.search("other")] == ["https://live.example.org"]
    assert replay.misses == 1 and live.queries == ["other"]


async def test_replay_fetcher_reraises_recorded_errors() -> None:
    page = FetchedPage(url=URL, final_url=URL, status=200, title="T", text="body")
    replay = ReplayFetcher(
        {URL: page, "https://bad.example.org": FetchError("403")}, FakeFetcher({})
    )
    assert (await replay.fetch(URL)).text == "body"
    try:
        await replay.fetch("https://bad.example.org")
    except FetchError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected the recorded error")


async def test_two_identical_runs_agree_fully(tmp_path: Path) -> None:
    oracle = builtin_pipelines(HARD)["oracle"]
    first, second = tmp_path / "a", tmp_path / "b"
    await run_eval({"full": oracle}, HARD[:2], reports_dir=first)
    await run_eval({"full": oracle}, HARD[:2], reports_dir=second)
    agree, matched, unmatched = run_agreement(load_dataset(), first, second)
    assert matched > 0 and agree == matched and unmatched == 0
    assert main(["agreement", str(first), str(second)]) == 0


async def test_variance_on_a_deterministic_fake_agrees_everywhere(tmp_path: Path) -> None:
    oracle = builtin_pipelines(HARD)["oracle"]
    await run_eval({"full": oracle}, HARD[:1], reports_dir=tmp_path)
    text = "The official table lists the figures for the season."
    llm = FakeLLM(
        {
            "factcheck.queries": {"queries": ["season table"]},
            "factcheck.retry": {"queries": []},
            "factcheck.assess": {
                "sources": [{"url": URL, "stance": "supports", "quote": text, "is_primary": True}],
                "next_step": "stop",
            },
            "factcheck.judge": {
                "verdict": "verified",
                "confidence": 0.9,
                "explanation": "ok",
                "evidence_urls": [URL],
            },
        }
    )
    search = FakeSearch(default=[_hit()])
    fetcher = FakeFetcher({URL: text})
    result = await run_variance(HARD, tmp_path, llm=llm, search=search, fetcher=fetcher)
    [doc] = result.docs
    assert doc.judge[1] > 0 and doc.judge[0] == doc.judge[1]
    assert doc.model[1] > 0 and doc.model[0] == doc.model[1]
    assert doc.search[0] == doc.search[1]
    # The replay pass sent nothing new to the live providers.
    assert doc.replay_misses == 0
    assert "| all |" in render_variance(result)
