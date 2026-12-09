"""Before/after measurement for the double judge (issue #20).

Reviews one smoke-set draft four times with the product defaults, alternating
``SECONDREAD_DOUBLE_JUDGE`` off, on, off, on. All four runs share one claim
store, so after the first run every review starts from the same claims and the
comparison isolates the verdict step. For each setting it reports how many
claims checked in both of its runs got the same verdict, plus how many claims
got a second judgment and how many came out as mixed evidence. Usage::

    uv run python -m scripts.measure_double_judge --out double-judge --max-cost 3

Needs ``ANTHROPIC_API_KEY`` and ``TAVILY_API_KEY`` (environment or ``.env``).
A review starts only if the spend so far plus the dearest review so far (or
``--first-estimate`` before any) stays under ``--max-cost``. Keys are never
printed. Writes ``double-judge.json`` and ``double-judge.md`` and appends the
markdown to ``$GITHUB_STEP_SUMMARY`` when set.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from eval.dataset import SeededDocument, load_dataset
from secondread.agents.factcheck.research import MIXED_EVIDENCE_NOTE
from secondread.cli.envfile import load_env_file, merge_env
from secondread.contracts import ProgressEvent, Report, Verdict
from secondread.orchestrator import AgentRegistry
from secondread.registry import CLAIM_REUSE_ENV, DOUBLE_JUDGE_ENV, EXTRACTION_CACHE_ENV

DEFAULT_DOC = "37-metlife-final"
"""Smoke-set draft used for the #20 measurements: 502 words, opinion profile."""

ORDER: tuple[bool, ...] = (False, True, False, True)
"""Double judge off/on per run, alternating so that drift over time is shared."""


@dataclass
class RunResult:
    index: int
    double_judge: bool
    verdicts: dict[str, str] = field(default_factory=dict)
    """Claim span ("start-end") to verdict, for claims the fact-checker checked."""
    second_judgments: int = 0
    mixed: int = 0
    must_fix: int = 0
    verdict_line: str = ""
    model_usd: float = 0.0
    llm_calls: int = 0
    search_calls: int = 0
    error: str = ""


@dataclass
class PairAgreement:
    double_judge: bool
    shared: int = 0
    agreeing: int = 0
    flips: list[str] = field(default_factory=list)

    @property
    def rate(self) -> str:
        return f"{self.agreeing}/{self.shared}" if self.shared else "n/a"


def run_result(index: int, double_judge: bool, report: Report) -> RunResult:
    result = RunResult(index=index, double_judge=double_judge)
    for entry in report.ledger.entries.values():
        if entry.verdict is Verdict.UNCHECKED:
            continue
        key = f"{entry.claim.span.start}-{entry.claim.span.end}"
        result.verdicts[key] = entry.verdict.value
        if any(step.input == "second judgment" for step in entry.research_trail):
            result.second_judgments += 1
        if entry.verdict_note == MIXED_EVIDENCE_NOTE:
            result.mixed += 1
    usage = report.usage
    result.must_fix = len(report.must_fix)
    result.verdict_line = report.verdict_line
    result.model_usd = usage.known_cost_usd
    result.llm_calls = usage.llm_calls
    result.search_calls = usage.search_calls
    return result


def agreement(runs: Sequence[RunResult], double_judge: bool) -> PairAgreement:
    pair = PairAgreement(double_judge=double_judge)
    mine = [r for r in runs if r.double_judge is double_judge and not r.error]
    if len(mine) < 2:
        return pair
    a, b = mine[0], mine[1]
    for key in sorted(set(a.verdicts) & set(b.verdicts), key=lambda k: int(k.split("-")[0])):
        pair.shared += 1
        if a.verdicts[key] == b.verdicts[key]:
            pair.agreeing += 1
        else:
            pair.flips.append(f"{key}: {a.verdicts[key]} / {b.verdicts[key]}")
    return pair


def render(
    doc: str, runs: Sequence[RunResult], pairs: Sequence[PairAgreement], skipped: int
) -> str:
    total = sum(r.model_usd for r in runs)
    rows = [
        "### Double judge: before and after (issue #20)",
        "",
        f"Draft `{doc}`, reviewed {len(runs)} time(s) with one shared claim store, "
        "double judge off/on alternating.",
        "",
        "| Setting | Verdicts agreeing between its two runs | Flips |",
        "| --- | --- | --- |",
    ]
    for p in pairs:
        rows.append(
            f"| double judge {'on' if p.double_judge else 'off'} | {p.rate} "
            f"| {'; '.join(p.flips) or '-'} |"
        )
    rows += [
        "",
        "| Run | Double judge | Checked | Second judgments | Mixed | Must fix | Model $ | LLM "
        "| Search | Verdict line |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in runs:
        if r.error:
            rows.append(f"| {r.index} | {'on' if r.double_judge else 'off'} | error: {r.error} |")
            continue
        rows.append(
            f"| {r.index} | {'on' if r.double_judge else 'off'} | {len(r.verdicts)} "
            f"| {r.second_judgments} | {r.mixed} | {r.must_fix} | {r.model_usd:.3f} "
            f"| {r.llm_calls} | {r.search_calls} | {r.verdict_line} |"
        )
    rows += ["", f"Model cost: **${total:.3f}** over {len(runs)} review(s)."]
    if skipped:
        rows.append(f"{skipped} review(s) skipped by the cost cap.")
    return "\n".join(rows) + "\n"


def _ignore(event: ProgressEvent) -> None:
    del event


async def review_runs(
    seeded: SeededDocument,
    env: Mapping[str, str],
    *,
    max_cost: float,
    first_estimate: float,
    registry_factory: Callable[[Mapping[str, str]], AgentRegistry] | None = None,
) -> tuple[list[RunResult], int]:
    """Review ``seeded`` once per entry of ``ORDER`` within ``max_cost``."""
    from secondread.pipeline import run_review
    from secondread.registry import aclose_registry, build_registry_from_env

    factory = registry_factory or build_registry_from_env
    results: list[RunResult] = []
    skipped = 0
    with tempfile.TemporaryDirectory(prefix="double-judge-") as store:
        for index, double_judge in enumerate(ORDER, start=1):
            spent = sum(r.model_usd for r in results)
            dearest = max((r.model_usd for r in results), default=first_estimate)
            if spent + dearest > max_cost:
                skipped += 1
                continue
            run_env = {
                **env,
                CLAIM_REUSE_ENV: str(Path(store) / "claims"),
                DOUBLE_JUDGE_ENV: "on" if double_judge else "off",
            }
            registry = factory(run_env)
            try:
                report = await run_review(
                    seeded.document, seeded.profile, _ignore, registry=registry
                )
                results.append(run_result(index, double_judge, report))
            except Exception as exc:  # report and keep measuring
                results.append(
                    RunResult(index=index, double_judge=double_judge, error=type(exc).__name__)
                )
            finally:
                await aclose_registry(registry)
    return results, skipped


def main(argv: Sequence[str] | None = None) -> int:
    from secondread.contracts import MissingSetup
    from secondread.registry import resolve_env_config

    parser = argparse.ArgumentParser(description="Double-judge before/after measurement.")
    parser.add_argument("--doc", default=DEFAULT_DOC)
    parser.add_argument("--out", type=Path, default=Path("double-judge"))
    parser.add_argument("--max-cost", type=float, default=3.0)
    parser.add_argument("--first-estimate", type=float, default=0.8)
    args = parser.parse_args(argv)

    env_file = Path(".env")
    base = merge_env(load_env_file(env_file) if env_file.is_file() else {}, os.environ)
    env = {k: v for k, v in base.items() if k not in (EXTRACTION_CACHE_ENV, "SECONDREAD_FAKE")}
    try:
        resolve_env_config(env)
    except MissingSetup as exc:
        print(str(exc), file=sys.stderr)  # names variables, never values
        return 2
    [seeded] = load_dataset(ids=[args.doc])
    runs, skipped = asyncio.run(
        review_runs(seeded, env, max_cost=args.max_cost, first_estimate=args.first_estimate)
    )
    pairs = [agreement(runs, False), agreement(runs, True)]
    text = render(args.doc, runs, pairs, skipped)
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "doc": args.doc,
        "runs": [asdict(r) for r in runs],
        "agreement": [{**asdict(p), "rate": p.rate} for p in pairs],
        "skipped_by_cost_cap": skipped,
    }
    (args.out / "double-judge.json").write_text(json.dumps(payload, indent=2) + "\n", "utf-8")
    (args.out / "double-judge.md").write_text(text, "utf-8")
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text)
    return 0 if any(not r.error for r in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
