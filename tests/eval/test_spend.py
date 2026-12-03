"""Spend cap, metered judge LLM, document lists and the smoke report (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.cli import CLIError, main, parse_doc_ids
from eval.dataset import DefectType, load_dataset
from eval.harness import run_eval, save_results
from eval.judge import TAG_CITATION, TAG_REAL, TAG_REBUTTAL, LLMJudge
from eval.smoke import COMMENT_MARKER, SMOKE_LIST, render_comment, smoke_summary
from eval.spend import MeteredLLM, SpendCap, run_cost
from secondread.contracts import (
    Document,
    Message,
    ModelTier,
    Profile,
    ProgressCallback,
    Report,
    Usage,
    UsageLine,
)
from secondread.testing.fakes import FakeLLM

DATASET = load_dataset()

# One million Sonnet output tokens: exactly $10.00 / 10 = $1.00 per run below.
ONE_DOLLAR = Usage.from_line(
    UsageLine.for_call(
        tag="factcheck.judge", model="claude-sonnet-5-5", tier="mid", output_tokens=100_000
    )
)


class PricedPipeline:
    """Returns an empty report that cost exactly ``dollars``."""

    def __init__(self, dollars: float = 1.0) -> None:
        self.usage = ONE_DOLLAR.model_copy(
            update={
                "lines": [
                    ONE_DOLLAR.lines[0].model_copy(update={"output_tokens": int(100_000 * dollars)})
                ]
            }
        )
        self.calls = 0

    async def __call__(
        self, doc: Document, profile: Profile, on_progress: ProgressCallback
    ) -> Report:
        self.calls += 1
        return Report(document_id=doc.id, profile=profile, verdict_line="ok", usage=self.usage)


def test_run_cost_adds_search_estimate() -> None:
    assert run_cost(ONE_DOLLAR) == pytest.approx(1.0)
    assert run_cost(ONE_DOLLAR + Usage(search_calls=10), search_price=0.01) == pytest.approx(1.1)


def test_cap_must_be_positive() -> None:
    with pytest.raises(ValueError):
        SpendCap(0)


async def test_max_cost_stops_before_crossing_the_cap_and_marks_partial() -> None:
    pipeline = PricedPipeline(1.0)
    spend = SpendCap(2.5, first_estimate=1.0)
    results = await run_eval({"full": pipeline}, DATASET[:5], spend=spend)
    # $0 + $1 fits, $1 + $1 fits, $2 + $1 would cross $2.50: stop there.
    assert pipeline.calls == 2
    assert len(results.scores) == 2
    assert results.partial is True
    assert results.spend_usd == pytest.approx(2.0)
    assert results.max_cost_usd == 2.5
    assert spend.skipped == 3
    assert "PARTIAL" in results.table()
    assert "Spent $2.00 of a $2.50 cap" in results.table()


async def test_first_estimate_blocks_an_expensive_first_document() -> None:
    pipeline = PricedPipeline(1.0)
    results = await run_eval(
        {"full": pipeline}, DATASET[:2], spend=SpendCap(1.0, first_estimate=1.5)
    )
    assert pipeline.calls == 0 and results.partial


async def test_in_flight_runs_count_against_the_cap() -> None:
    pipeline = PricedPipeline(1.0)
    spend = SpendCap(2.5, first_estimate=1.0)
    await run_eval({"full": pipeline}, DATASET[:5], spend=spend, concurrency=5)
    assert pipeline.calls == 2  # never three reservations of $1 under $2.50


async def test_under_the_cap_is_not_partial() -> None:
    results = await run_eval(
        {"full": PricedPipeline(0.5)}, DATASET[:2], spend=SpendCap(10.0, first_estimate=1.0)
    )
    assert len(results.scores) == 2 and not results.partial
    assert "PARTIAL" not in results.table()


async def test_judge_spend_is_metered_and_counted() -> None:
    llm = FakeLLM(
        {TAG_REAL: {"real": True}, TAG_CITATION: {"supports": True}, TAG_REBUTTAL: {"score": 3}},
        models={"mid": "claude-sonnet-5-5", "strong": "claude-opus-5-5"},
    )
    metered = MeteredLLM(llm)
    reply = await metered.complete(
        [Message(role="user", content="one two three")], model_tier=ModelTier.MID, tag=TAG_REAL
    )
    assert metered.usage == reply.usage
    spend = SpendCap(100.0, first_estimate=1.0, meters=[metered])
    spend.record("full", ONE_DOLLAR)
    assert spend.spent == pytest.approx(1.0 + (metered.usage.cost_usd or 0))
    assert spend.estimate("full") > 1.0  # includes the judge's cost per run
    assert LLMJudge(metered) is not None


def test_parse_doc_ids(tmp_path: Path) -> None:
    assert parse_doc_ids("") is None
    assert parse_doc_ids("a, b,") == ["a", "b"]
    listing = tmp_path / "docs.txt"
    listing.write_text("# comment\n\nx  # trailing\ny\n", encoding="utf-8")
    assert parse_doc_ids(f"@{listing}") == ["x", "y"]
    (tmp_path / "empty.txt").write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(CLIError):
        parse_doc_ids(f"@{tmp_path / 'empty.txt'}")
    with pytest.raises(CLIError):
        parse_doc_ids(f"@{tmp_path / 'missing.txt'}")


def test_smoke_list_names_three_documents_covering_both_profiles() -> None:
    ids = parse_doc_ids(f"@{SMOKE_LIST}")
    assert ids == [
        "35-postgres-18-upgrade",
        "37-metlife-final",
        "39-logical-replication-reporting",
    ]
    docs = load_dataset(ids=ids)
    assert {d.profile for d in docs} == {Profile.OPINION, Profile.DESIGN_DOC}
    wrong = sum(len(d.of_type(DefectType.WRONG_FACT)) for d in docs)
    assert wrong == 14


def test_cli_run_with_smoke_list_and_max_cost(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code = main(
        [
            "run",
            "-p",
            "oracle",
            "--docs",
            f"@{SMOKE_LIST}",
            "--max-cost",
            "1",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "3 documents" in out and "Spent $0.00 of a $1.00 cap" in out
    assert main(["run", "-p", "oracle", "--max-cost", "0", "--no-save"]) == 2


async def test_smoke_report_and_baseline_comparison(tmp_path: Path) -> None:
    results = await run_eval(
        {"full": PricedPipeline(1.0)},
        load_dataset(ids=parse_doc_ids(f"@{SMOKE_LIST}")),
        spend=SpendCap(10.0, first_estimate=1.0),
    )
    summary = smoke_summary(results)
    assert summary["full"]["wrong_fact"] == [0, 14]
    assert summary["full"]["cost_per_doc"] == pytest.approx(1.0)
    baseline = {
        "source": "main @ abc123",
        "pipelines": {"full": {**summary["full"], "wrong_fact": [10, 14]}},
    }
    comment = render_comment(summary, baseline, spend_usd=results.spend_usd)
    assert comment.startswith(COMMENT_MARKER)
    assert "| Wrong facts caught | 0/14 (-10) | 10/14 |" in comment
    assert "main @ abc123" in comment and "Spent $3.00" in comment
    assert "No baseline on file" in render_comment(summary, None)

    json_path, _ = save_results(results, tmp_path)
    base_path = tmp_path / "base.json"
    assert main(["smoke-report", str(json_path), "--write-baseline", str(base_path)]) == 0
    assert json.loads(base_path.read_text())["pipelines"]["full"]["wrong_fact"] == [0, 14]
    assert main(["smoke-report", str(json_path), "--baseline", str(base_path)]) == 0
