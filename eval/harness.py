"""Run ``ReviewPipeline``s over the seeded dataset and score every report.

``run_eval`` accepts any callables of the ``run_review`` shape
(``(doc, profile, on_progress) -> Awaitable[Report]``), keyed by a display
name (e.g. ``baseline``, ``fixed``, ``full``). Every document runs
``repeats`` times per pipeline. A pipeline that raises or times out is scored
as an empty report with ``error`` set, so failures lower recall instead of
aborting the run. The exception is a fatal provider error (rejected key, no
credit, missing setup): every later call would fail and cost time, so the run
stops, keeps the scores it has and records why in ``EvalResults.aborted``.
Each score is also appended to a checkpoint file as it completes, so a run
that dies still leaves its results on disk. Wall-clock seconds are measured
here, around the pipeline call only (scoring and judging are excluded).
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from eval.dataset import SeededDocument
from eval.judge import EvalJudge
from eval.metrics import DocScore, score_report
from eval.results import EvalResults, render_costs, render_misses
from eval.spend import SpendCap
from secondread.contracts import Profile, ProgressEvent, Report, ReviewPipeline

RESULTS_DIR = Path(__file__).parent / "results"
"""Where run outputs are written (gitignored)."""

FATAL_ERRORS = ("AuthError", "MissingSetup")
"""Error types that stop the whole run: retrying cannot help."""


def is_fatal(error: str | None) -> bool:
    """True if a run's error means every further run would fail the same way."""
    return error is not None and error.startswith(FATAL_ERRORS)


def _ignore_progress(event: ProgressEvent) -> None:
    return None


def _error_text(exc: BaseException) -> str:
    """Type and a short message; never more than 200 characters."""
    message = str(exc).splitlines()[0] if str(exc) else ""
    return f"{type(exc).__name__}: {message}"[:200] if message else type(exc).__name__


def _save_report(path: Path, report: Report) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")


async def run_one(
    name: str,
    pipeline: ReviewPipeline,
    seeded: SeededDocument,
    *,
    repeat: int = 0,
    judge: EvalJudge | None = None,
    time_limit: float | None = None,
    auto_profile: bool = False,
    reports_dir: Path | None = None,
) -> DocScore:
    """Run one pipeline once on one document and score the report.

    With ``reports_dir``, the report itself is saved there as
    ``<pipeline>-<doc id>-r<repeat>.json`` so findings can be inspected later.
    """
    doc = seeded.document
    profile = Profile.AUTO if auto_profile else seeded.profile
    error: str | None = None
    started = time.monotonic()
    try:
        report = await asyncio.wait_for(pipeline(doc, profile, _ignore_progress), time_limit)
    except Exception as exc:  # scored as an empty report
        error = "timeout" if isinstance(exc, TimeoutError) else _error_text(exc)
        report = Report(document_id=doc.id, profile=seeded.profile, verdict_line="(failed)")
    seconds = time.monotonic() - started
    if reports_dir is not None and error is None:
        _save_report(reports_dir / f"{name}-{seeded.id}-r{repeat}.json", report)
    return await score_report(
        seeded, report, pipeline=name, repeat=repeat, seconds=seconds, error=error, judge=judge
    )


async def run_eval(
    pipelines: Mapping[str, ReviewPipeline],
    dataset: Sequence[SeededDocument],
    *,
    repeats: int = 1,
    judge: EvalJudge | None = None,
    concurrency: int = 1,
    time_limit: float | None = None,
    auto_profile: bool = False,
    on_score: Callable[[DocScore], None] | None = None,
    checkpoint: Path | None = None,
    reports_dir: Path | None = None,
    spend: SpendCap | None = None,
    judge_repeats: int | None = None,
    first_repeat: int = 0,
) -> EvalResults:
    """Run every pipeline ``repeats`` times over ``dataset`` and collect scores.

    ``judge_repeats`` limits the judge to the first that many repeats (by repeat
    number); later repeats are scored in code only, which is all catch rates
    and false alarms need. ``first_repeat`` numbers this invocation's repeats
    from that value, so a later run can add repeats to an earlier one (see
    ``merge_results``).

    ``concurrency`` bounds how many (pipeline, document, repeat) runs are in
    flight at once. ``auto_profile`` passes ``Profile.AUTO`` instead of the
    answer key's profile. ``on_score`` is called as each score completes.
    ``checkpoint`` is a JSON-lines file each score is appended to as it
    completes. A fatal provider error stops the run early (see module docstring).
    ``spend`` caps the dollars spent: before each run starts it estimates the
    spend so far plus the runs in flight plus this one, and if that would cross
    the cap, the run is skipped and the results are marked ``partial``.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if first_repeat < 0 or (judge_repeats is not None and judge_repeats < 0):
        raise ValueError("first_repeat and judge_repeats cannot be negative")
    if not pipelines:
        raise ValueError("no pipelines to run")
    gate = asyncio.Semaphore(max(1, concurrency))
    aborted: list[str] = []
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)

    async def task(
        name: str, pipeline: ReviewPipeline, seeded: SeededDocument, r: int
    ) -> DocScore | None:
        async with gate:
            if aborted:
                return None  # the run was stopped; do not start more work
            if spend is not None and not spend.reserve(name):
                return None  # the next run would cross the spend cap
            try:
                score = await run_one(
                    name,
                    pipeline,
                    seeded,
                    repeat=r,
                    judge=judge if judge_repeats is None or r < judge_repeats else None,
                    time_limit=time_limit,
                    auto_profile=auto_profile,
                    reports_dir=reports_dir,
                )
            finally:
                if spend is not None:
                    spend.release(name)
            if spend is not None:
                spend.record(name, score.usage)
        if is_fatal(score.error):
            aborted.append(score.error or "fatal error")
        if checkpoint is not None:
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(score.model_dump_json() + "\n")
        if on_score is not None:
            on_score(score)
        return score

    jobs = [
        task(name, pipeline, seeded, r)
        for name, pipeline in pipelines.items()
        for r in range(first_repeat, first_repeat + repeats)
        for seeded in dataset
    ]
    scores = await asyncio.gather(*jobs)
    return EvalResults(
        pipelines=list(pipelines),
        doc_ids=[d.id for d in dataset],
        repeats=first_repeat + repeats,
        judged=judge is not None and (judge_repeats is None or judge_repeats > first_repeat),
        judge_repeats=judge_repeats if judge is not None else None,
        # A fatal error is the reason the run stopped, not a result worth scoring.
        scores=[s for s in scores if s is not None and not is_fatal(s.error)],
        aborted=aborted[0] if aborted else None,
        partial=spend is not None and spend.skipped > 0,
        spend_usd=spend.spent if spend is not None else None,
        max_cost_usd=spend.cap if spend is not None else None,
    )


def merge_results(parts: Sequence[EvalResults]) -> EvalResults:
    """One result set from several invocations that ran different repeats.

    Scores are pooled; the same (pipeline, document, repeat) twice is an error.
    Spend adds up, and the result is partial or aborted if any part was.
    """
    if not parts:
        raise ValueError("nothing to merge")
    seen: set[tuple[str, str, int]] = set()
    scores = []
    for part in parts:
        for s in part.scores:
            key = (s.pipeline, s.doc_id, s.repeat)
            if key in seen:
                raise ValueError(f"repeat {s.repeat} of {s.pipeline} on {s.doc_id} is in two parts")
            seen.add(key)
            scores.append(s)
    pipelines = list(dict.fromkeys(p for part in parts for p in part.pipelines))
    doc_ids = list(dict.fromkeys(d for part in parts for d in part.doc_ids))
    spends = [part.spend_usd for part in parts if part.spend_usd is not None]
    judged_repeats = {s.repeat for s in scores if s.judged}
    return EvalResults(
        pipelines=pipelines,
        doc_ids=doc_ids,
        repeats=max(part.repeats for part in parts),
        judged=bool(judged_repeats),
        judge_repeats=(max(judged_repeats) + 1)
        if judged_repeats and len(judged_repeats) < max(part.repeats for part in parts)
        else None,
        started_at=min(part.started_at for part in parts),
        scores=scores,
        aborted=next((part.aborted for part in parts if part.aborted), None),
        partial=any(part.partial for part in parts),
        spend_usd=sum(spends) if spends else None,
    )


def save_results(results: EvalResults, directory: Path | None = None) -> tuple[Path, Path]:
    """Write ``<stamp>.json`` (all scores) and ``<stamp>.md`` (the table)."""
    root = directory or RESULTS_DIR
    root.mkdir(parents=True, exist_ok=True)
    stamp = results.started_at.strftime("%Y%m%dT%H%M%SZ")
    json_path = root / f"{stamp}.json"
    md_path = root / f"{stamp}.md"
    json_path.write_text(results.model_dump_json(indent=2), encoding="utf-8")
    misses = render_misses(results)
    costs = render_costs(results)
    body = results.table() + "".join("\n\n" + part for part in (costs, misses) if part)
    md_path.write_text(body + "\n", encoding="utf-8")
    return json_path, md_path


_REPEAT_SUFFIX = re.compile(r"^(?P<rest>.+)-r(?P<repeat>\d+)$")


def _parse_report_name(
    stem: str, dataset: Mapping[str, SeededDocument]
) -> tuple[str, SeededDocument, int] | None:
    """Split ``<pipeline>-<doc id>-r<repeat>`` into its parts, or None if it is not one.

    Pipeline names and document ids both contain hyphens, so the document id is
    found by matching known ids against the end of the name.
    """
    match = _REPEAT_SUFFIX.match(stem)
    if match is None:
        return None
    rest = match.group("rest")
    for doc_id, seeded in dataset.items():
        suffix = f"-{doc_id}"
        if rest.endswith(suffix) and len(rest) > len(suffix):
            return rest[: -len(suffix)], seeded, int(match.group("repeat"))
    return None


def load_saved_reports(
    dataset: Sequence[SeededDocument], reports_dir: Path
) -> list[tuple[str, SeededDocument, int, Report]]:
    """Every saved report in ``reports_dir`` as (pipeline, document, repeat, report).

    Reads ``<pipeline>-<doc id>-r<repeat>.json`` files, as written by
    ``run_eval(reports_dir=...)``. Files that are not saved reports for a
    document in ``dataset`` are skipped.
    """
    by_id = {d.id: d for d in dataset}
    found: list[tuple[str, SeededDocument, int, Report]] = []
    for path in sorted(reports_dir.glob("*.json")):
        parsed = _parse_report_name(path.stem, by_id)
        if parsed is None:
            continue
        pipeline, seeded, repeat = parsed
        report = Report.model_validate_json(path.read_text(encoding="utf-8"))
        found.append((pipeline, seeded, repeat, report))
    return found


async def rescore_reports(
    dataset: Sequence[SeededDocument],
    reports_dir: Path,
    *,
    judge: EvalJudge | None = None,
) -> EvalResults:
    """Score reports a past run saved, with the current scoring rules.

    Without ``judge`` this costs nothing: precision and citation validity come
    out ``n/a``. With one, the saved reports are judged again (the judge's
    model calls cost money, the reviews are not rerun). Timings are not known.
    """
    scores = [
        await score_report(seeded, report, pipeline=pipeline, repeat=repeat, judge=judge)
        for pipeline, seeded, repeat, report in load_saved_reports(dataset, reports_dir)
    ]
    pipelines = list(dict.fromkeys(s.pipeline for s in scores))
    return EvalResults(
        pipelines=pipelines,
        doc_ids=list(dict.fromkeys(s.doc_id for s in scores)),
        repeats=max((s.repeat for s in scores), default=0) + 1,
        judged=judge is not None,
        scores=scores,
    )
