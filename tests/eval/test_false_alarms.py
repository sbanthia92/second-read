"""True-fact controls, false alarms, miss breakdown, intervals and judge agreement."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest

from eval.agreement import KAPPA_RELIABLE, agreement, cohen_kappa, sample_judgements
from eval.cli import main
from eval.dataset import DefectType, SeededDocument, load_dataset
from eval.diagnose import MissDiagnosis, MissStage
from eval.fake_pipeline import builtin_pipelines
from eval.harness import rescore_reports, run_eval, save_results
from eval.metrics import DefectOutcome, JudgeRecord
from eval.results import miss_breakdown, render_intervals, wilson
from secondread.contracts import AgentName, Finding, Report, Severity
from tests.eval.helpers import TEXT

HARD = [d for d in load_dataset() if 31 <= int(d.id[:2]) <= 40]


def _doc(defects: list[dict[str, Any]]) -> SeededDocument:
    return SeededDocument.model_validate(
        {
            "id": "t",
            "title": "t",
            "genre": "football_blog",
            "profile": "opinion",
            "text": TEXT,
            "defects": defects,
        }
    )


def test_hard_documents_carry_30_to_50_sourced_controls() -> None:
    controls = [c for d in HARD for c in d.of_type(DefectType.TRUE_FACT)]
    assert 30 <= len(controls) <= 50
    assert all(c.source_url and c.source_url.startswith("https://") for c in controls)
    assert all(d.of_type(DefectType.TRUE_FACT) for d in HARD)


def test_true_fact_needs_a_source_url() -> None:
    with pytest.raises(ValueError, match="true_fact needs source_url"):
        _doc([{"id": "t1", "type": "true_fact", "quote": "The club was founded in 1892."}])


def test_true_fact_must_not_overlap_a_defect() -> None:
    founded = "The club was founded in 1892."
    with pytest.raises(ValueError, match="true_fact overlaps wrong_fact"):
        _doc(
            [
                {"id": "w", "type": "wrong_fact", "quote": founded},
                {"id": "t1", "type": "true_fact", "quote": "1892", "source_url": "https://a.b/"},
            ]
        )
    # A verified-fact conflict marks the same kind of span and may coincide.
    doc = _doc(
        [
            {"id": "c", "type": "conflict", "rule": "rebuttal_on_verified_fact", "quote": founded},
            {"id": "t1", "type": "true_fact", "quote": founded, "source_url": "https://a.b/"},
        ]
    )
    assert len(doc.of_type(DefectType.TRUE_FACT)) == 1


async def test_oracle_verifies_every_true_fact_and_raises_no_false_alarm() -> None:
    pipelines = builtin_pipelines(HARD)
    results = await run_eval({"oracle": pipelines["oracle"]}, HARD)
    s = results.summary()["oracle"]
    assert s["false_alarm_rate"].mean == 0.0
    assert s["true_fact_verified_rate"].mean == 1.0
    assert s["missed.not_extracted"].mean == 0.0


async def test_noisy_pipeline_has_false_alarms_and_a_miss_breakdown() -> None:
    pipelines = builtin_pipelines(HARD)
    results = await run_eval({"noisy": pipelines["noisy"]}, HARD)
    s = results.summary()["noisy"]
    rate = s["false_alarm_rate"].mean
    assert rate is not None and 0 < rate < 0.5
    verified = s["true_fact_verified_rate"].mean
    assert verified is not None and verified < 1.0
    missed = [k for k in s if k.startswith("missed.")]
    assert sum(s[k].mean or 0 for k in missed) > 0
    assert "False-alarm rate" in render_intervals(results)


async def test_unsupported_finding_on_a_true_fact_is_a_false_alarm() -> None:
    seeded = HARD[0]
    control = seeded.of_type(DefectType.TRUE_FACT)[0]

    async def flag(doc: Any, profile: Any, on_progress: Any) -> Report:
        finding = Finding(
            agent=AgentName.FACTCHECK,
            severity=Severity.UNSUPPORTED,
            span=control.located,
            message="no source",
        )
        return Report(document_id=doc.id, profile=profile, verdict_line="x", must_fix=[finding])

    results = await run_eval({"flag": flag}, [seeded])
    (score,) = results.scores
    assert score.false_alarms == 1
    assert score.true_facts == len(seeded.of_type(DefectType.TRUE_FACT))


def _outcome(stage: MissStage | None) -> DefectOutcome:
    miss = MissDiagnosis(stage=stage, quote="q", detail="d") if stage is not None else None
    return DefectOutcome(defect_id="d", type=DefectType.WRONG_FACT, caught=False, miss=miss)


def test_miss_breakdown_buckets() -> None:
    counts = miss_breakdown(
        [
            _outcome(MissStage.NOT_EXTRACTED),
            _outcome(MissStage.COULD_NOT_VERIFY),
            _outcome(MissStage.COULD_NOT_VERIFY),
            _outcome(MissStage.JUDGED_VERIFIED),
            _outcome(MissStage.NOT_CHECKED),
            _outcome(MissStage.SPAN_TOO_WIDE),
        ]
    )
    assert counts == {
        "missed.not_extracted": 1,
        "missed.could_not_verify": 2,
        "missed.wrongly_verified": 1,
        "missed.over_cap": 1,
        "missed.other": 1,
    }
    # No ledger (the single-prompt baseline): no breakdown at all.
    assert set(miss_breakdown([_outcome(None)]).values()) == {None}


def test_wilson_interval() -> None:
    assert wilson(0, 0) is None
    lo, hi = wilson(13, 19) or (0, 0)
    assert lo == pytest.approx(0.460, abs=0.005) and hi == pytest.approx(0.848, abs=0.005)
    lo, hi = wilson(0, 10) or (1, 1)
    assert lo == 0.0 and 0.25 < hi < 0.33


def test_cohen_kappa() -> None:
    assert cohen_kappa([]) is None
    assert cohen_kappa([(True, True), (False, False)]) == 1.0
    assert cohen_kappa([(True, False), (False, True)]) == pytest.approx(-1.0)
    pairs = [(True, True)] * 20 + [(False, False)] * 5 + [(True, False)] * 3 + [(False, True)] * 2
    assert cohen_kappa(pairs) == pytest.approx(0.556, abs=0.001)  # 25/30 agree, p_e 0.624


async def test_judge_sample_and_agreement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = await run_eval({"oracle": builtin_pipelines(HARD)["oracle"]}, HARD[:2])
    score = results.scores[0]
    score.judgements = [
        JudgeRecord(
            kind="citation", statement=f"s{i}", url="https://x/", excerpt="e", decision=i % 2 == 0
        )
        for i in range(20)
    ] + [JudgeRecord(kind="precision", statement=f"p{i}", decision=True) for i in range(20)]
    rows = sample_judgements(results, n=30)
    assert len(rows) == 30
    assert sum(r["kind"] == "citation" for r in rows) == 15
    json_path, _ = save_results(results, tmp_path)

    labels = tmp_path / "labels.csv"
    assert main(["judge-sample", str(json_path), "--n", "30", "--out", str(labels)]) == 0
    with labels.open(encoding="utf-8", newline="") as handle:
        filled = list(csv.DictReader(handle))
    for row in filled:  # the person agrees with the judge on every row
        row["human"] = row["judge"]
    with labels.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(filled[0]))
        writer.writeheader()
        writer.writerows(filled)
    overall = agreement(labels)[-1]
    assert overall.labelled == 30 and overall.kappa == 1.0 and overall.kappa >= KAPPA_RELIABLE
    assert main(["judge-agreement", str(labels)]) == 0
    assert "| overall | 30 | 30 | 1.00 | yes |" in capsys.readouterr().out


async def test_judge_sample_needs_a_judged_run(tmp_path: Path) -> None:
    results = await run_eval({"oracle": builtin_pipelines(HARD)["oracle"]}, HARD[:1])
    json_path, _ = save_results(results, tmp_path)
    assert main(["judge-sample", str(json_path), "--out", str(tmp_path / "x.csv")]) == 2


async def test_rescore_computes_the_new_metrics(tmp_path: Path) -> None:
    pipelines = builtin_pipelines(HARD)
    await run_eval({"noisy": pipelines["noisy"]}, HARD, reports_dir=tmp_path)
    rescored = await rescore_reports(load_dataset(), tmp_path)
    s = rescored.summary()["noisy"]
    assert s["false_alarm_rate"].mean is not None and s["false_alarm_rate"].mean > 0
    assert s["true_fact_verified_rate"].mean is not None


def test_results_saved_with_the_old_field_still_load() -> None:
    from eval.metrics import DocScore

    score = DocScore.model_validate({"pipeline": "full", "doc_id": "x", "true_facts_flagged": 2})
    assert score.false_alarms == 0


async def test_rescore_with_a_judge_rejudges_saved_reports(tmp_path: Path) -> None:
    from tests.eval.helpers import StubJudge

    pipelines = builtin_pipelines(HARD)
    await run_eval({"noisy": pipelines["noisy"]}, HARD[:1], reports_dir=tmp_path)
    judge = StubJudge()
    rescored = await rescore_reports(load_dataset(), tmp_path, judge=judge)
    assert rescored.judged is True
    assert judge.calls
    assert any(s.judgements for s in rescored.scores)


async def test_a_stalled_judge_call_gives_no_decision() -> None:
    import asyncio

    from eval.judge import LLMJudge
    from secondread.contracts import Evidence

    class Stalled:
        async def complete(self, *args: object, **kwargs: object) -> object:
            await asyncio.sleep(10)
            raise AssertionError("not reached")

    judge = LLMJudge(Stalled(), time_limit=0.01)  # type: ignore[arg-type]
    evidence = Evidence(url="https://example.org/a", title="A", excerpt="text")
    assert await judge.supports("a statement", evidence) is None
