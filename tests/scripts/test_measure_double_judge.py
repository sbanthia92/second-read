"""The double-judge measurement script, offline (demo registry and hand-built runs)."""

from __future__ import annotations

from collections.abc import Mapping

from eval.dataset import load_dataset
from scripts.measure_double_judge import (
    DEFAULT_DOC,
    ORDER,
    RunResult,
    agreement,
    render,
    review_runs,
)
from secondread.mcp_local.demo import demo_registry
from secondread.orchestrator import AgentRegistry
from secondread.registry import CLAIM_REUSE_ENV, DOUBLE_JUDGE_ENV


def test_agreement_counts_claims_checked_in_both_runs_of_a_setting() -> None:
    runs = [
        RunResult(1, False, {"0-5": "verified", "10-20": "wrong", "30-40": "verified"}),
        RunResult(2, True, {"0-5": "verified", "10-20": "unsupported"}),
        RunResult(3, False, {"0-5": "verified", "10-20": "unsupported"}),
        RunResult(4, True, {"0-5": "verified", "10-20": "unsupported", "50-60": "wrong"}),
    ]
    off, on = agreement(runs, False), agreement(runs, True)
    assert (off.shared, off.agreeing, off.flips) == (2, 1, ["10-20: wrong / unsupported"])
    assert (on.shared, on.agreeing, on.rate) == (2, 2, "2/2")
    text = render("doc", runs, [off, on], skipped=0)
    assert "| double judge off | 1/2 | 10-20: wrong / unsupported |" in text
    assert "| double judge on | 2/2 | - |" in text


def test_agreement_needs_two_runs() -> None:
    runs = [RunResult(1, False, {"0-5": "verified"}), RunResult(2, True, error="AuthError")]
    assert agreement(runs, True).rate == "n/a"


async def test_runs_alternate_the_setting_share_a_store_and_respect_the_cap() -> None:
    [seeded] = load_dataset(ids=[DEFAULT_DOC])
    seen: list[dict[str, str]] = []

    def factory(env: Mapping[str, str]) -> AgentRegistry:
        seen.append({k: env[k] for k in (CLAIM_REUSE_ENV, DOUBLE_JUDGE_ENV)})
        return demo_registry(delay=0.0)

    runs, skipped = await review_runs(
        seeded, {}, max_cost=3.0, first_estimate=0.8, registry_factory=factory
    )
    assert skipped == 0
    assert [r.double_judge for r in runs] == list(ORDER)
    assert [s[DOUBLE_JUDGE_ENV] for s in seen] == ["off", "on", "off", "on"]
    assert len({s[CLAIM_REUSE_ENV] for s in seen}) == 1  # one shared claim store
    assert all(not r.error and r.verdict_line for r in runs)

    # A cap below the first estimate skips everything.
    runs, skipped = await review_runs(
        seeded, {}, max_cost=0.5, first_estimate=0.8, registry_factory=factory
    )
    assert (runs, skipped) == ([], len(ORDER))
