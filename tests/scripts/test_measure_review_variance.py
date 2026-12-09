"""The review-level variance script, offline (demo registry and hand-built runs)."""

from __future__ import annotations

from collections.abc import Mapping

from eval.dataset import load_dataset
from scripts.measure_review_variance import (
    DEFAULT_DOC,
    ClaimRow,
    RunResult,
    depth_of,
    group_claims,
    render_markdown,
    review_runs,
    summarize,
)
from secondread.contracts import (
    AgentName,
    Claim,
    ClaimType,
    LedgerEntry,
    ResearchAction,
    ResearchStep,
    Span,
)
from secondread.mcp_local.demo import demo_registry
from secondread.orchestrator import AgentRegistry


def row(start: int, end: int, verdict: str, depth: str = "deep", text: str = "") -> ClaimRow:
    return ClaimRow(
        start=start,
        end=end,
        text=text or f"claim {start}",
        standalone="",
        type="factual",
        depth=depth,
        verdict=verdict,
    )


def test_depth_comes_from_the_research_trail() -> None:
    claim = Claim(text="x", span=Span(start=0, end=1), type=ClaimType.FACTUAL, importance=0.5)

    def entry(summary: str | None) -> LedgerEntry:
        trail = []
        if summary is not None:
            trail.append(
                ResearchStep(
                    agent=AgentName.FACTCHECK,
                    iteration=1,
                    action=ResearchAction.SEARCH,
                    input="q",
                    summary=summary,
                )
            )
        return LedgerEntry(claim=claim, research_trail=trail)

    assert depth_of(entry("5 result(s) (deep research).")) == "deep"
    assert depth_of(entry("5 result(s) (single search).")) == "single"
    assert depth_of(entry(None)) == "none"


def test_claims_line_up_by_overlapping_spans() -> None:
    runs = [
        RunResult(0, claims=[row(0, 40, "verified"), row(50, 90, "wrong")]),
        # Same first claim with a slightly different quote; second claim flips.
        RunResult(1, claims=[row(2, 40, "verified", text="laim 0"), row(50, 90, "unsupported")]),
        # Misses the second claim, finds a new one.
        RunResult(2, claims=[row(0, 40, "verified"), row(120, 150, "verified")]),
    ]
    groups = group_claims(runs)
    assert [g.present() for g in groups] == [3, 2, 1]
    data = summarize(runs, groups)
    assert data["distinct_claims"] == 3
    assert data["in_every_run"] == 1
    assert data["wording_same"] == "0/1"
    assert data["verdict_same"] == "1/1"
    assert data["claims_per_run"] == [2, 2, 2]

    report = render_markdown("doc", runs, groups, data)
    assert "| claim 50 | 2/3 ⚠️ | deep, deep, - ⚠️ | wrong, unsupported, - ⚠️ | differs ⚠️ |" in (
        report
    )


async def test_runs_on_the_demo_registry_and_respect_the_cost_cap() -> None:
    [seeded] = load_dataset(ids=[DEFAULT_DOC])

    def factory(env: Mapping[str, str]) -> AgentRegistry:
        del env
        return demo_registry(delay=0.0)

    runs, skipped = await review_runs(
        seeded, {}, runs=2, max_cost=3.0, first_estimate=0.9, registry_factory=factory
    )
    assert skipped == 0
    assert [r.index for r in runs] == [0, 1]
    assert all(not r.error and r.verdict_line for r in runs)
    assert all(r.planted_total == 5 for r in runs)

    none, skipped = await review_runs(
        seeded, {}, runs=2, max_cost=0.5, first_estimate=0.9, registry_factory=factory
    )
    assert none == [] and skipped == 2
