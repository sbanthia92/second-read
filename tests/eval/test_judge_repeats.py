"""Judging only some repeats, adding repeats later, and merging the results."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.cli import main
from eval.dataset import load_dataset
from eval.fake_pipeline import builtin_pipelines
from eval.harness import merge_results, run_eval, save_results
from tests.eval.helpers import StubJudge

HARD = [d for d in load_dataset() if 31 <= int(d.id[:2]) <= 40][:2]


def _noisy() -> dict[str, object]:
    return {"full": builtin_pipelines(HARD)["noisy"]}


async def test_judge_repeats_judges_only_the_first_repeats() -> None:
    judge = StubJudge()
    results = await run_eval(_noisy(), HARD, repeats=3, judge=judge, judge_repeats=1)  # type: ignore[arg-type]
    assert {s.repeat for s in results.scores if s.judged} == {0}
    assert {s.repeat for s in results.scores if not s.judged} == {1, 2}
    assert results.judged and results.judge_repeats == 1
    summary = results.summary()["full"]
    # Judged metrics come from the judged repeat alone; code-scored ones from all three.
    assert summary["citation_validity"].n == 1
    assert summary["recall.wrong_fact"].n == 3
    assert "first 1 repeat(s) only" in results.table()


async def test_first_repeat_numbers_an_added_run() -> None:
    results = await run_eval(_noisy(), HARD, repeats=2, first_repeat=1)  # type: ignore[arg-type]
    assert {s.repeat for s in results.scores} == {1, 2}
    assert results.repeats == 3
    assert not results.judged


async def test_merge_pools_a_judged_run_with_added_repeats(tmp_path: Path) -> None:
    first = await run_eval(_noisy(), HARD, judge=StubJudge())  # type: ignore[arg-type]
    more = await run_eval(_noisy(), HARD, repeats=2, first_repeat=1)  # type: ignore[arg-type]
    merged = merge_results([first, more])
    assert merged.repeats == 3 and merged.judge_repeats == 1
    assert len(merged.scores) == 3 * len(HARD)
    assert merged.summary()["full"]["recall.wrong_fact"].n == 3
    assert merged.summary()["full"]["citation_validity"].n == 1
    with pytest.raises(ValueError, match="in two parts"):
        merge_results([first, first])

    a, _ = save_results(first, tmp_path / "a")
    b, _ = save_results(more, tmp_path / "b")
    assert main(["merge", str(a), str(b), "--out", str(tmp_path / "merged")]) == 0
    assert list((tmp_path / "merged").glob("*.json"))
    assert main(["merge", str(a), str(a), "--out", str(tmp_path / "x")]) == 2


def test_judge_repeats_needs_the_judge() -> None:
    assert main(["run", "-p", "oracle", "--docs", HARD[0].id, "--judge-repeats", "1"]) == 2
    assert main(["run", "-p", "oracle", "--docs", HARD[0].id, "--first-repeat", "-1"]) == 2
