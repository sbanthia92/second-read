"""Command line: ``uv run python -m eval <command>``.

Commands:

- ``validate``: load the dataset and check every answer-key span.
- ``list``: list the seeded documents and their defect counts.
- ``run``: run pipelines over the dataset and print the results table.
- ``rescore``: score the saved reports of a past run again, offline and free,
  or with ``--judge`` re-judge them (the judge's calls cost; reviews are reused).
- ``smoke-report``: the smoke-run comment (metrics vs a baseline) from a results file.
- ``judge-sample`` / ``judge-agreement``: check the LLM judge against hand labels.
- ``variance``: split run-to-run variation into model and search causes on a
  saved run's claims (costs money; live providers from ``.env``).
- ``agreement``: verdict agreement between two saved runs (free).
- ``merge``: pool the results of runs that covered different repeats.

Pipelines (``-p``, repeatable) are either built-in names or import specs:

- ``oracle``, ``oracle-no-rules``, ``noisy``, ``empty``: offline
  ``FakeAgent`` pipelines (see ``eval.fake_pipeline``).
- ``baseline``: the single-prompt reviewer; needs ``--llm``.
- ``NAME=module:attr`` or ``module:attr``: any ``ReviewPipeline`` callable,
  e.g. ``full=secondread.pipeline:run_review``.

``--llm module:attr`` names a zero-argument callable returning an
``LLMClient`` (reads its own key from the environment). It powers the baseline
and, with ``--judge``, the LLM judge. Keys are never printed.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

from eval.agreement import agreement, render_agreement, sample_judgements, write_csv
from eval.baseline import BaselineReviewer
from eval.dataset import DatasetError, DefectType, SeededDocument, load_dataset
from eval.fake_pipeline import builtin_pipelines
from eval.harness import RESULTS_DIR, merge_results, rescore_reports, run_eval, save_results
from eval.judge import LLMJudge
from eval.metrics import DocScore
from eval.results import EvalResults, render_costs, render_misses
from eval.smoke import (
    SMOKE_BASELINE,
    baseline_payload,
    load_results,
    render_comment,
    smoke_summary,
    write_json,
)
from eval.spend import DEFAULT_FIRST_ESTIMATE, MeteredLLM, SpendCap, run_cost
from secondread.contracts import LLMClient, ReviewPipeline, utcnow


class CLIError(Exception):
    """A usage error shown to the user without a traceback."""


def import_spec(spec: str) -> Any:
    """Import ``module:attr`` (attr may be dotted)."""
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise CLIError(f"expected module:attr, got {spec!r}")
    try:
        obj: Any = importlib.import_module(module_name)
        for part in attr.split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError) as exc:
        raise CLIError(f"cannot import {spec!r}: {exc}") from exc
    return obj


def make_llm(spec: str | None) -> LLMClient | None:
    """Build the LLM client from ``--llm``, or None."""
    if spec is None:
        return None
    factory = import_spec(spec)
    if not callable(factory):
        raise CLIError(f"{spec!r} is not callable")
    return cast(LLMClient, factory())


def resolve_pipelines(
    specs: Sequence[str], dataset: Sequence[SeededDocument], llm: LLMClient | None
) -> dict[str, ReviewPipeline]:
    """Map ``-p`` values to named pipelines."""
    builtins = builtin_pipelines(dataset)
    out: dict[str, ReviewPipeline] = {}
    for spec in specs:
        name, sep, target = spec.partition("=")
        if not sep:
            name, target = spec, spec
        if target in builtins:
            out[name] = builtins[target]
        elif target == "baseline":
            if llm is None:
                raise CLIError("the baseline pipeline needs --llm module:factory")
            out[name] = BaselineReviewer(llm)
        elif ":" in target:
            obj = import_spec(target)
            if not callable(obj):
                raise CLIError(f"{target!r} is not callable")
            out[name if sep else target.rpartition(":")[2]] = cast(ReviewPipeline, obj)
        else:
            known = ", ".join([*builtins, "baseline"])
            raise CLIError(f"unknown pipeline {target!r}; use one of {known} or module:attr")
    return out


def _progress(score: DocScore) -> None:
    status = f"error: {score.error}" if score.error else "ok"
    caught = sum(o.caught for o in score.defects)
    print(
        f"  {score.pipeline} r{score.repeat} {score.doc_id}: "
        f"{caught}/{len(score.defects)} caught, {score.seconds:.1f}s, {status}",
        file=sys.stderr,
    )


def cmd_validate(args: argparse.Namespace) -> int:
    docs = load_dataset(args.data)
    controls = sum(len(d.of_type(DefectType.TRUE_FACT)) for d in docs)
    total = sum(len(d.defects) for d in docs) - controls
    print(
        f"ok: {len(docs)} documents, {total} seeded defects, {controls} true-fact controls, "
        "all spans valid"
    )
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    docs = load_dataset(args.data)
    types = list(DefectType)
    print("| id | profile | words | " + " | ".join(t.value for t in types) + " |")
    print("|" + "---|" * (3 + len(types)))
    for d in docs:
        counts = [str(len(d.of_type(t))) for t in types]
        row = [d.id, d.profile.value, str(d.document.word_count), *counts]
        print("| " + " | ".join(row) + " |")
    return 0


def _print_results(results: EvalResults) -> None:
    """The table, the missed defects and, when there is a ledger, why they were missed."""
    print(results.table())
    missed = {p: m for p, m in results.missed().items() if m}
    if missed:
        print("\nMissed defects:")
        for pipeline, entries in missed.items():
            print(f"- {pipeline}: " + "; ".join(entries))
    costs = render_costs(results)
    if costs:
        print("\n" + costs)
    misses = render_misses(results)
    if misses:
        print("\n" + misses)


def cmd_variance(args: argparse.Namespace) -> int:
    from eval.live import load_env
    from eval.variance import render_variance, run_variance
    from secondread.registry import build_registry_from_env

    reports = Path(args.reports)
    if not reports.is_dir():
        raise CLIError(f"no such directory: {reports}")
    load_env()
    registry = build_registry_from_env()
    dataset = load_dataset(args.data, ids=parse_doc_ids(args.docs))

    def progress(doc: Any, usage: Any) -> None:
        print(
            f"{doc.doc_id}: judge {doc.judge}, model {doc.model}, search {doc.search}; "
            f"model cost so far ${usage.known_cost_usd:.2f}",
            file=sys.stderr,
            flush=True,
        )

    result = asyncio.run(
        run_variance(
            dataset,
            reports,
            llm=registry.llm,
            search=registry.search,
            fetcher=registry.fetcher,
            on_doc=progress,
        )
    )
    if not result.docs:
        raise CLIError(f"no saved full-pipeline reports for known documents in {reports}")
    print(render_variance(result), end="")
    return 0


def cmd_agreement(args: argparse.Namespace) -> int:
    from eval.variance import run_agreement

    for path in (args.first, args.second):
        if not Path(path).is_dir():
            raise CLIError(f"no such directory: {path}")
    agree, matched, unmatched = run_agreement(
        load_dataset(args.data), Path(args.first), Path(args.second)
    )
    if not matched:
        raise CLIError("no claims matched between the two runs")
    print(
        f"Verdicts agree on {agree} of {matched} matched claims ({agree / matched:.0%}); "
        f"{unmatched} claim(s) had no match in the other run."
    )
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    from eval.smoke import load_results

    parts = []
    for path in args.results:
        if not Path(path).is_file():
            raise CLIError(f"no such results file: {path}")
        parts.append(load_results(Path(path)))
    try:
        merged = merge_results(parts)
    except ValueError as exc:
        raise CLIError(str(exc)) from None
    _print_results(merged)
    json_path, md_path = save_results(merged, args.out)
    print(f"\nwrote {json_path} and {md_path}", file=sys.stderr)
    return 0


def cmd_rescore(args: argparse.Namespace) -> int:
    reports = Path(args.reports)
    if not reports.is_dir():
        raise CLIError(f"no such directory: {reports}")
    llm = make_llm(args.llm)
    if args.judge and llm is None:
        raise CLIError("--judge needs --llm module:factory")
    judge_llm = MeteredLLM(llm) if args.judge and llm is not None else None
    judge = LLMJudge(judge_llm) if judge_llm is not None else None
    results = asyncio.run(rescore_reports(load_dataset(args.data), reports, judge=judge))
    if not results.scores:
        raise CLIError(f"no saved reports for known documents in {reports}")
    if judge_llm is not None:
        results = results.model_copy(update={"spend_usd": run_cost(judge_llm.usage)})
    _print_results(results)
    if judge_llm is None:
        print(
            "\nRescored offline from saved reports: no judge, so precision and citation "
            "validity are n/a.",
            file=sys.stderr,
        )
    if args.out is not None:
        json_path, md_path = save_results(results, args.out)
        print(f"\nwrote {json_path} and {md_path}", file=sys.stderr)
    return 0


def parse_doc_ids(value: str) -> list[str] | None:
    """``--docs``: comma-separated ids, or ``@file`` with one id per line.

    In a file, blank lines and text after ``#`` are ignored. Returns None for
    an empty value (all documents).
    """
    if value.startswith("@"):
        path = Path(value[1:])
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CLIError(f"cannot read document list {path}: {exc.strerror}") from None
        ids = [line.split("#", 1)[0].strip() for line in text.splitlines()]
        ids = [i for i in ids if i]
        if not ids:
            raise CLIError(f"document list {path} names no documents")
        return ids
    ids = [i.strip() for i in value.split(",") if i.strip()]
    return ids or None


def cmd_run(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.data, ids=parse_doc_ids(args.docs))
    llm = make_llm(args.llm)
    if args.judge and llm is None:
        raise CLIError("--judge needs --llm module:factory")
    if args.max_cost is not None and args.max_cost <= 0:
        raise CLIError("--max-cost must be a positive number of dollars")
    if args.judge_repeats is not None and not args.judge:
        raise CLIError("--judge-repeats needs --judge")
    if args.judge_repeats is not None and args.judge_repeats < 1:
        raise CLIError("--judge-repeats must be at least 1")
    if args.first_repeat < 0:
        raise CLIError("--first-repeat cannot be negative")
    pipelines = resolve_pipelines(args.pipeline or ["oracle"], dataset, llm)
    judge_llm = MeteredLLM(llm) if args.judge and llm is not None else None
    judge = LLMJudge(judge_llm) if judge_llm is not None else None
    spend = None
    if args.max_cost is not None:
        spend = SpendCap(
            args.max_cost,
            first_estimate=args.first_estimate,
            meters=[judge_llm] if judge_llm is not None else [],
        )
    checkpoint = reports_dir = None
    if not args.no_save:
        stamp = utcnow().strftime("%Y%m%dT%H%M%SZ")
        checkpoint = args.out / f"{stamp}.partial.jsonl"
        reports_dir = args.out / f"{stamp}-reports"
    results = asyncio.run(
        run_eval(
            pipelines,
            dataset,
            repeats=args.repeats,
            judge=judge,
            concurrency=args.concurrency,
            time_limit=args.timeout,
            auto_profile=args.auto_profile,
            on_score=None if args.quiet else _progress,
            checkpoint=checkpoint,
            reports_dir=reports_dir,
            spend=spend,
            judge_repeats=args.judge_repeats,
            first_repeat=args.first_repeat,
        )
    )
    _print_results(results)
    if not args.no_save:
        json_path, md_path = save_results(results, args.out)
        print(f"\nwrote {json_path} and {md_path}", file=sys.stderr)
    if results.aborted:
        print(
            f"\nerror: run stopped early: {results.aborted}. Results so far were kept.",
            file=sys.stderr,
        )
        return 3
    if results.partial:
        print(
            f"\nwarning: run is partial: the next document would have crossed the "
            f"${args.max_cost:.2f} cap.",
            file=sys.stderr,
        )
    return 0


def cmd_smoke_report(args: argparse.Namespace) -> int:
    path = Path(args.results)
    if not path.is_file():
        raise CLIError(f"no such results file: {path}")
    results = load_results(path)
    if args.write_baseline:
        write_json(Path(args.write_baseline), baseline_payload(results, args.source))
        print(f"wrote {args.write_baseline}", file=sys.stderr)
        return 0
    baseline = None
    if args.baseline and Path(args.baseline).is_file():
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    print(
        render_comment(
            smoke_summary(results),
            baseline,
            spend_usd=results.spend_usd,
            partial=results.partial,
            run_url=args.run_url,
        ),
        end="",
    )
    return 0


def cmd_judge_sample(args: argparse.Namespace) -> int:
    path = Path(args.results)
    if not path.is_file():
        raise CLIError(f"no such results file: {path}")
    rows = sample_judgements(load_results(path), n=args.n, seed=args.seed)
    if not rows:
        raise CLIError("the run has no judge decisions (was it run with --judge?)")
    write_csv(rows, Path(args.out))
    print(
        f"wrote {len(rows)} judge decisions to {args.out}; fill the human column with "
        "yes or no, then run judge-agreement on it",
        file=sys.stderr,
    )
    return 0


def cmd_judge_agreement(args: argparse.Namespace) -> int:
    path = Path(args.labels)
    if not path.is_file():
        raise CLIError(f"no such file: {path}")
    results = agreement(path)
    if results[-1].labelled == 0:
        raise CLIError("no rows have both a judge and a human label")
    print(render_agreement(results), end="")
    return 0


def cmd_canary(args: argparse.Namespace) -> int:
    from eval import canary

    code, summary = canary.run(
        pipeline=args.pipeline,
        directory=args.data,
        ids=canary.read_ids(args.list),
        doc_id=args.doc,
        out=args.out,
        timeout=args.timeout,
    )
    print(summary, end="")
    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as fh:
            fh.write(summary)
    return code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval", description="Second Read eval")
    parser.add_argument("--data", type=Path, default=None, help="dataset directory")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate", help="validate the dataset").set_defaults(func=cmd_validate)
    sub.add_parser("list", help="list seeded documents").set_defaults(func=cmd_list)
    run = sub.add_parser("run", help="run pipelines and print the results table")
    run.add_argument("-p", "--pipeline", action="append", help="pipeline name or NAME=mod:attr")
    run.add_argument("--repeats", type=int, default=1, help="runs per document (default 1)")
    run.add_argument(
        "--docs", default="", help="comma-separated document ids, or @FILE (one id per line)"
    )
    run.add_argument("--llm", default=None, help="module:factory returning an LLMClient")
    run.add_argument("--judge", action="store_true", help="use the LLM judge (needs --llm)")
    run.add_argument("--concurrency", type=int, default=1)
    run.add_argument("--timeout", type=float, default=None, help="seconds per document run")
    run.add_argument("--auto-profile", action="store_true", help="pass profile=auto")
    run.add_argument(
        "--max-cost",
        type=float,
        default=None,
        metavar="DOLLARS",
        help="stop before a document would push spend past this cap; the run is marked partial",
    )
    run.add_argument(
        "--first-estimate",
        type=float,
        default=DEFAULT_FIRST_ESTIMATE,
        metavar="DOLLARS",
        help=f"assumed cost of a pipeline's first document (default {DEFAULT_FIRST_ESTIMATE})",
    )
    run.add_argument(
        "--judge-repeats",
        type=int,
        default=None,
        metavar="N",
        help="judge only repeats numbered below N (catch rates and false alarms need no judge)",
    )
    run.add_argument(
        "--first-repeat",
        type=int,
        default=0,
        metavar="N",
        help="number this run's repeats from N, to add repeats to an earlier run (see merge)",
    )
    run.add_argument("--out", type=Path, default=RESULTS_DIR, help="results directory")
    run.add_argument("--no-save", action="store_true", help="do not write result files")
    run.add_argument("-q", "--quiet", action="store_true", help="no per-document progress")
    run.set_defaults(func=cmd_run)
    rescore = sub.add_parser(
        "rescore", help="score a past run's saved reports again, offline and free"
    )
    rescore.add_argument("reports", type=Path, help="a results/<stamp>-reports directory")
    rescore.add_argument("--llm", default=None, help="module:factory returning an LLMClient")
    rescore.add_argument(
        "--judge", action="store_true", help="judge the saved reports again (needs --llm; costs)"
    )
    rescore.add_argument("--out", type=Path, default=None, help="save the results here")
    rescore.set_defaults(func=cmd_rescore)
    variance = sub.add_parser(
        "variance", help="split run-to-run variation into model and search causes (costs)"
    )
    variance.add_argument("reports", type=Path, help="a results/<stamp>-reports directory")
    variance.add_argument("--docs", default="", help="document ids or @FILE (default: all)")
    variance.set_defaults(func=cmd_variance)
    merge = sub.add_parser("merge", help="pool results files that ran different repeats")
    merge.add_argument("results", nargs="+", type=Path, help="results/<stamp>.json files")
    merge.add_argument("--out", type=Path, default=RESULTS_DIR, help="results directory")
    merge.set_defaults(func=cmd_merge)
    agree = sub.add_parser("agreement", help="verdict agreement between two saved runs (free)")
    agree.add_argument("first", type=Path, help="a results/<stamp>-reports directory")
    agree.add_argument("second", type=Path, help="another run's reports directory")
    agree.set_defaults(func=cmd_agreement)
    smoke = sub.add_parser(
        "smoke-report", help="markdown summary of a smoke run, compared with a baseline"
    )
    smoke.add_argument("results", type=Path, help="a results/<stamp>.json file")
    smoke.add_argument("--baseline", default=str(SMOKE_BASELINE), help="baseline summary JSON")
    smoke.add_argument("--run-url", default=None, help="link to the workflow run")
    smoke.add_argument(
        "--write-baseline", default=None, metavar="FILE", help="write a baseline summary instead"
    )
    smoke.add_argument("--source", default="main", help="where the baseline came from")
    smoke.set_defaults(func=cmd_smoke_report)
    sample = sub.add_parser(
        "judge-sample", help="write judge decisions to a CSV for hand labelling"
    )
    sample.add_argument("results", type=Path, help="a judged results/<stamp>.json file")
    sample.add_argument("--n", type=int, default=30, help="decisions to sample (default 30)")
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--out", type=Path, required=True, help="CSV to write")
    sample.set_defaults(func=cmd_judge_sample)
    agree = sub.add_parser(
        "judge-agreement", help="Cohen's kappa between the judge and hand labels"
    )
    agree.add_argument("labels", type=Path, help="a CSV from judge-sample, human column filled")
    agree.set_defaults(func=cmd_judge_agreement)
    canary = sub.add_parser(
        "canary", help="review one seeded article and check its planted errors are caught"
    )
    canary.add_argument(
        "--pipeline", default="eval.live:full", help="mod:attr or built-in name (default: real)"
    )
    canary.add_argument(
        "--list",
        type=Path,
        default=Path(__file__).parent / "canary.txt",
        help="document ids to rotate through (default eval/canary.txt)",
    )
    canary.add_argument("--doc", default=None, help="document id (default: rotate by day)")
    canary.add_argument("--out", type=Path, default=None, help="write the report markdown here")
    canary.add_argument(
        "--summary", type=Path, default=None, help="append the summary here (e.g. step summary)"
    )
    canary.add_argument("--timeout", type=float, default=900.0, help="seconds (default 900)")
    canary.set_defaults(func=cmd_canary)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    args = build_parser().parse_args(argv)
    func = cast(Callable[[argparse.Namespace], int], args.func)
    try:
        return func(args)
    except (CLIError, DatasetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
