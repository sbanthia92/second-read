"""The daily canary: document list, rotation, scoring and exit codes (offline)."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import pytest

from eval import canary
from eval.cli import main
from eval.dataset import DatasetError, load_dataset
from secondread.contracts import Document, Profile, ProgressCallback, Report


def test_canary_documents_are_short_with_two_or_three_planted_errors() -> None:
    ids = canary.read_ids()
    assert ids
    for doc in load_dataset(ids=ids):
        assert 2 <= len(doc.of_type(*canary.PLANTED_TYPES)) <= 3, doc.id
        assert len(doc.text.split()) <= 250, f"{doc.id}: keep canary documents short"


def test_read_ids_skips_comments_and_blanks(tmp_path: Path) -> None:
    path = tmp_path / "list.txt"
    path.write_text("# header\n\n01-leicester-money  # note\n04-var\n", encoding="utf-8")
    assert canary.read_ids(path) == ["01-leicester-money", "04-var"]


def test_every_listed_document_passes_with_the_oracle() -> None:
    for doc_id in canary.read_ids():
        code, summary = canary.run(pipeline="oracle", doc_id=doc_id)
        assert code == canary.EXIT_OK, summary
        assert f"`{doc_id}`" in summary


def test_empty_pipeline_misses_and_fails() -> None:
    code, summary = canary.run(pipeline="empty", doc_id="03-invincibles")
    assert code == canary.EXIT_MISSED
    assert "Planted errors caught: 0/3" in summary
    assert "Missed: " in summary


def test_report_written(tmp_path: Path) -> None:
    out = tmp_path / "report.md"
    canary.run(pipeline="oracle", out=out)
    assert out.read_text(encoding="utf-8").strip()


class _Boom:
    async def __call__(
        self, doc: Document, profile: Profile, on_progress: ProgressCallback
    ) -> Report:
        raise RuntimeError("provider down\nsecond line")


def test_review_failure_is_an_error() -> None:
    seeded = load_dataset(ids=["01-leicester-money"])[0]
    result, report = asyncio.run(canary.run_canary(_Boom(), seeded))
    assert report is None
    assert result.exit_code == canary.EXIT_REVIEW_FAILED
    assert result.error == "RuntimeError: provider down"
    assert "ERROR" in result.summary()


def test_rotation_covers_every_document_once_per_cycle() -> None:
    docs = load_dataset(ids=canary.read_ids())
    days = [date(2027, 1, 1).toordinal() + i for i in range(len(docs))]
    picked = {canary.pick_document(docs, date.fromordinal(d)).id for d in days}
    assert picked == {d.id for d in docs}
    first = canary.pick_document(docs, date(2027, 1, 1))
    after_cycle = date.fromordinal(date(2027, 1, 1).toordinal() + len(docs))
    assert canary.pick_document(docs, after_cycle).id == first.id


def test_no_documents_is_a_setup_error() -> None:
    with pytest.raises(DatasetError):
        canary.pick_document([], date(2027, 1, 1))


def test_bad_pipeline_spec() -> None:
    with pytest.raises(DatasetError):
        canary.resolve_pipeline("not-a-pipeline", [])


def test_cli_appends_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    summary = tmp_path / "summary.md"
    code = main(["canary", "--pipeline", "oracle", "--summary", str(summary)])
    assert code == 0
    assert "PASS" in summary.read_text(encoding="utf-8")
    assert "PASS" in capsys.readouterr().out
