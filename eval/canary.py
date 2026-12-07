"""Daily end-to-end canary: review one short seeded article and check its planted errors are caught.

The canary rotates through the seeded documents listed in ``eval/canary.txt``
(one per day, by day of the year), reviews that day's document with the real
pipeline and passes only if every planted error (``wrong_fact`` and
``unsupported``; two or three per listed document) is matched by a finding,
using the eval's matching rules (see ``eval/README.md``). False alarms on
``true_fact`` controls are reported but do not fail the run.

Usage::

    uv run python -m eval canary --out canary-report.md        # real review, needs keys
    uv run python -m eval canary --pipeline oracle             # offline, free

Exit codes: 0 every planted error caught; 1 at least one missed; 2 setup error
(bad arguments or dataset); 3 the review itself failed or timed out.
"""

from __future__ import annotations

import asyncio
import importlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from eval.dataset import DatasetError, DefectType, SeededDocument, load_dataset
from eval.fake_pipeline import builtin_pipelines
from eval.items import ItemKind, report_items
from eval.metrics import FACT_SEVERITIES, item_matches, true_fact_outcomes
from secondread.contracts import ProgressEvent, Report, ReviewPipeline

CANARY_LIST = Path(__file__).parent / "canary.txt"
"""Document ids the canary rotates through (one per line, ``#`` comments)."""

DEFAULT_PIPELINE = "eval.live:full"
"""The real pipeline, keys from the environment or ``.env``."""

PLANTED_TYPES = (DefectType.WRONG_FACT, DefectType.UNSUPPORTED)
"""Defect types that fail the canary when missed."""

EXIT_OK, EXIT_MISSED, EXIT_SETUP, EXIT_REVIEW_FAILED = 0, 1, 2, 3


@dataclass
class CanaryResult:
    """Outcome of one canary run."""

    doc_id: str
    caught: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    false_alarms: int = 0
    controls: int = 0
    cost_usd: float | None = None
    notes: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def exit_code(self) -> int:
        """Process exit code for this result."""
        if self.error is not None:
            return EXIT_REVIEW_FAILED
        return EXIT_MISSED if self.missed else EXIT_OK

    def summary(self) -> str:
        """Markdown summary (for the terminal and the workflow summary)."""
        status = {EXIT_OK: "PASS", EXIT_MISSED: "FAIL", EXIT_REVIEW_FAILED: "ERROR"}
        lines = [f"### Second Read canary: {status[self.exit_code]} (`{self.doc_id}`)", ""]
        if self.error is not None:
            lines.append(f"The review did not finish: {self.error}")
        else:
            total = len(self.caught) + len(self.missed)
            lines.append(f"Planted errors caught: {len(self.caught)}/{total}")
            if self.missed:
                lines.append(f"Missed: {', '.join(self.missed)}")
            if self.controls:
                lines.append(f"False alarms on true facts: {self.false_alarms}/{self.controls}")
            cost = "unknown" if self.cost_usd is None else f"${self.cost_usd:.2f}"
            lines.append(f"Model cost: {cost}")
        if self.notes:
            lines += ["", "Report notes:", *(f"- {n}" for n in self.notes)]
        return "\n".join(lines) + "\n"


def pick_document(docs: Sequence[SeededDocument], today: date) -> SeededDocument:
    """The document for ``today``: rotate by day of the year."""
    if not docs:
        raise DatasetError("no canary documents found")
    ordered = sorted(docs, key=lambda d: d.id)
    return ordered[today.timetuple().tm_yday % len(ordered)]


def check_report(seeded: SeededDocument, report: Report) -> CanaryResult:
    """Which planted errors the report caught, and false alarms on controls."""
    items = report_items(report)
    result = CanaryResult(doc_id=seeded.id, notes=list(report.notes))
    for defect in seeded.of_type(*PLANTED_TYPES):
        hit = any(item_matches(item, defect) for item in items)
        (result.caught if hit else result.missed).append(defect.id)
    fact_items = [i for i in items if i.kind is ItemKind.FINDING and i.severity in FACT_SEVERITIES]
    result.controls, result.false_alarms, _ = true_fact_outcomes(seeded, report, fact_items)
    result.cost_usd = report.usage.cost_usd
    return result


def _ignore_progress(event: ProgressEvent) -> None:
    del event


async def run_canary(
    pipeline: ReviewPipeline, seeded: SeededDocument, *, limit_s: float = 900.0
) -> tuple[CanaryResult, Report | None]:
    """Review ``seeded`` with ``pipeline`` and check the result."""
    try:
        async with asyncio.timeout(limit_s):
            report = await pipeline(seeded.document, seeded.profile, _ignore_progress)
    except TimeoutError:
        return CanaryResult(doc_id=seeded.id, error=f"timed out after {limit_s:.0f}s"), None
    except Exception as exc:  # any failure of the review is a canary failure
        message = str(exc).splitlines()[0] if str(exc) else ""
        error = f"{type(exc).__name__}: {message}".rstrip(": ")
        return CanaryResult(doc_id=seeded.id, error=error), None
    return check_report(seeded, report), report


def resolve_pipeline(spec: str, docs: Sequence[SeededDocument]) -> ReviewPipeline:
    """A built-in offline pipeline name (``oracle``, ``empty``...) or ``module:attr``."""
    builtins = builtin_pipelines(docs)
    if spec in builtins:
        return builtins[spec]
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise DatasetError(f"pipeline must be a built-in name or module:attr, got {spec!r}")
    pipeline: ReviewPipeline = getattr(importlib.import_module(module_name), attr)
    return pipeline


def render(report: Report, seeded: SeededDocument) -> str:
    """The report as markdown, as the CLI prints it."""
    from secondread.report import render_markdown

    return render_markdown(report, seeded.document)


def read_ids(path: Path = CANARY_LIST) -> list[str]:
    """Document ids in a list file: one per line, ``#`` starts a comment."""
    ids = [line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [i for i in ids if i]


def run(
    *,
    pipeline: str = DEFAULT_PIPELINE,
    directory: Path | None = None,
    ids: list[str] | None = None,
    doc_id: str | None = None,
    today: date | None = None,
    out: Path | None = None,
    timeout: float = 900.0,
) -> tuple[int, str]:
    """Run the canary; returns (exit code, markdown summary). Writes the report to ``out``."""
    docs = load_dataset(directory, ids=[doc_id] if doc_id else (ids or read_ids()))
    seeded = pick_document(docs, today or date.today())
    result, report = asyncio.run(
        run_canary(resolve_pipeline(pipeline, docs), seeded, limit_s=timeout)
    )
    if out is not None and report is not None:
        out.write_text(render(report, seeded), encoding="utf-8")
    return result.exit_code, result.summary()
