"""Review-level variance (issue #20): review one draft several times and compare.

Measurement only. Runs the real review (product defaults, fresh registry and
no extraction cache each time) on one seeded smoke-set document, then lines
the runs up claim by claim:

- **extracted**: which claims each run pulled out (matched across runs by
  overlapping spans in the document);
- **wording**: whether a claim matched across runs was quoted and restated
  the same way;
- **depth**: whether it got deep research, a single search, or none;
- **verdict**: the fact-check verdict each run gave it;

plus each run's verdict line and how many of the document's planted wrong
facts it caught. Usage::

    uv run python -m scripts.measure_review_variance --out review-variance --max-cost 3

Needs ``ANTHROPIC_API_KEY`` and ``TAVILY_API_KEY`` (environment or ``.env``).
A review starts only if the spend so far plus the dearest review so far (or
``--first-estimate`` before any) stays under ``--max-cost``. Keys are never
printed. Writes ``review-variance.json`` and ``review-variance.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

from eval.dataset import DefectType, SeededDocument, load_dataset
from secondread.agents.factcheck.research import DEPTH_DEEP, DEPTH_SINGLE
from secondread.cli.envfile import load_env_file, merge_env
from secondread.contracts import (
    LedgerEntry,
    ProgressEvent,
    Report,
    ResearchAction,
)
from secondread.orchestrator import AgentRegistry

DEFAULT_DOC = "37-metlife-final"
"""Smoke-set draft: 502 words, opinion profile, five planted wrong facts."""

DROPPED_VARS = ("SECONDREAD_EXTRACTION_CACHE", "SECONDREAD_FAKE")
"""Settings that would let a re-review reuse earlier work."""

MATCH_OVERLAP = 0.5
"""Two claims are the same claim when their spans share at least this share
of the shorter span."""

ABSENT = "-"


# ---------------------------------------------------------------------------
# Per-run facts
# ---------------------------------------------------------------------------


@dataclass
class ClaimRow:
    """One claim as one run saw it."""

    start: int
    end: int
    text: str
    standalone: str
    type: str
    depth: str
    verdict: str


@dataclass
class RunResult:
    index: int
    verdict_line: str = ""
    profile: str = ""
    claims: list[ClaimRow] = field(default_factory=list)
    planted_caught: list[str] = field(default_factory=list)
    planted_total: int = 0
    must_fix: int = 0
    unverified: int = 0
    notes: list[str] = field(default_factory=list)
    model_usd: float = 0.0
    priced: bool = True
    llm_calls: int = 0
    search_calls: int = 0
    fetch_calls: int = 0
    seconds: float = 0.0
    error: str = ""


def depth_of(entry: LedgerEntry) -> str:
    """deep, single or none, from the claim's research trail."""
    summaries = [s.summary for s in entry.research_trail if s.action is ResearchAction.SEARCH]
    if any(DEPTH_DEEP in s for s in summaries):
        return "deep"
    if any(DEPTH_SINGLE in s for s in summaries):
        return "single"
    return "none"


def planted_caught(seeded: SeededDocument, report: Report) -> tuple[list[str], int]:
    """Planted wrong facts a must-fix finding overlaps."""
    planted = seeded.of_type(DefectType.WRONG_FACT)
    caught = [
        d.id
        for d in planted
        if any(f.span is not None and f.span.overlaps(d.located) for f in report.must_fix)
    ]
    return caught, len(planted)


def run_result(index: int, seeded: SeededDocument, report: Report) -> RunResult:
    caught, total = planted_caught(seeded, report)
    usage = report.usage
    claims = [
        ClaimRow(
            start=e.claim.span.start,
            end=e.claim.span.end,
            text=e.claim.text,
            standalone=e.claim.standalone,
            type=e.claim.type.value,
            depth=depth_of(e),
            verdict=e.verdict.value,
        )
        for e in sorted(report.ledger.entries.values(), key=lambda e: e.claim.span.start)
    ]
    return RunResult(
        index=index,
        verdict_line=report.verdict_line,
        profile=report.profile.value,
        claims=claims,
        planted_caught=caught,
        planted_total=total,
        must_fix=len(report.must_fix),
        unverified=len(report.unverified),
        notes=list(report.notes),
        model_usd=usage.known_cost_usd,
        priced=usage.priced,
        llm_calls=usage.llm_calls,
        search_calls=usage.search_calls,
        fetch_calls=usage.fetch_calls,
        seconds=usage.seconds,
    )


# ---------------------------------------------------------------------------
# Lining claims up across runs
# ---------------------------------------------------------------------------


def same_claim(a: ClaimRow, b: ClaimRow) -> bool:
    shared = min(a.end, b.end) - max(a.start, b.start)
    shorter = min(a.end - a.start, b.end - b.start)
    return shorter > 0 and shared / shorter >= MATCH_OVERLAP


@dataclass
class Group:
    """One claim across runs: ``rows[i]`` is run i's version, or None."""

    rows: list[ClaimRow | None]

    @property
    def start(self) -> int:
        return min(r.start for r in self.rows if r is not None)

    def present(self) -> int:
        return sum(r is not None for r in self.rows)

    def values(self, attr: str) -> list[str]:
        return [getattr(r, attr) if r is not None else ABSENT for r in self.rows]

    def stable(self, attr: str) -> bool:
        return len(set(self.values(attr))) == 1


def group_claims(runs: Sequence[RunResult]) -> list[Group]:
    """Match each run's claims to the others by span; one group per distinct claim.

    Each run contributes at most one claim to a group (the first that
    overlaps); an unmatched claim starts a new group.
    """
    groups: list[Group] = []
    for index, run in enumerate(runs):
        for row in run.claims:
            for group in groups:
                if group.rows[index] is None and any(
                    other is not None and same_claim(row, other) for other in group.rows
                ):
                    group.rows[index] = row
                    break
            else:
                rows: list[ClaimRow | None] = [None] * len(runs)
                rows[index] = row
                groups.append(Group(rows))
    return sorted(groups, key=lambda g: g.start)


def pairwise(values: Sequence[str]) -> tuple[int, int]:
    pairs = list(combinations(values, 2))
    return sum(a != b for a, b in pairs), len(pairs)


def summarize(runs: Sequence[RunResult], groups: Sequence[Group]) -> dict[str, object]:
    n = len(runs)
    in_all = [g for g in groups if g.present() == n]
    flips = [g for g in in_all if not g.stable("verdict")]

    def share(items: Sequence[Group], attr: str) -> str:
        return f"{sum(g.stable(attr) for g in items)}/{len(items)}"

    differ = total = 0
    for group in in_all:
        d, t = pairwise(group.values("verdict"))
        differ, total = differ + d, total + t
    return {
        "runs": n,
        "claims_per_run": [len(r.claims) for r in runs],
        "distinct_claims": len(groups),
        "in_every_run": len(in_all),
        "wording_same": share(in_all, "text"),
        "standalone_same": share(in_all, "standalone"),
        "depth_same": share(in_all, "depth"),
        "verdict_same": share(in_all, "verdict"),
        "verdict_pair_disagreement": differ / total if total else 0.0,
        "verdict_flips_with_depth_change": sum(not g.stable("depth") for g in flips),
        "verdict_flips_with_wording_change": sum(
            not (g.stable("text") and g.stable("standalone")) for g in flips
        ),
        "verdict_lines": [r.verdict_line for r in runs],
        "planted_caught": [f"{len(r.planted_caught)}/{r.planted_total}" for r in runs],
        "model_usd": sum(r.model_usd for r in runs),
        "priced": all(r.priced for r in runs),
        "search_calls": sum(r.search_calls for r in runs),
        "fetch_calls": sum(r.fetch_calls for r in runs),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _cell(text: str, limit: int = 70) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_markdown(
    doc_id: str, runs: Sequence[RunResult], groups: Sequence[Group], data: Mapping[str, object]
) -> str:
    n = data["runs"]
    cost = f"${data['model_usd']:.2f}" + ("" if data["priced"] else " (lower bound)")
    lines = [
        f"### Review-level variance (issue #20): `{doc_id}`, {n} runs",
        "",
        f"- Claims extracted per run: {data['claims_per_run']}; "
        f"{data['distinct_claims']} distinct claims, {data['in_every_run']} found in every run.",
        f"- Of the claims found in every run: same quote {data['wording_same']}, "
        f"same restatement {data['standalone_same']}, same research depth "
        f"{data['depth_same']}, same verdict {data['verdict_same']} "
        f"(pairwise verdict disagreement {data['verdict_pair_disagreement']:.0%}).",
        f"- Verdict flips that also changed depth: {data['verdict_flips_with_depth_change']}; "
        f"that also changed wording: {data['verdict_flips_with_wording_change']}.",
        f"- Planted wrong facts caught per run: {data['planted_caught']}.",
        f"- Cost: model {cost}, {data['search_calls']} searches, {data['fetch_calls']} fetches.",
        "",
        "| Run | Verdict line | Must fix | Unverified | Model $ | Notes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in runs:
        if r.error:
            lines.append(f"| {r.index + 1} | failed: {_cell(r.error)} | | | | |")
            continue
        notes = _cell("; ".join(r.notes), 80) or ""
        lines.append(
            f"| {r.index + 1} | {_cell(r.verdict_line, 90)} | {r.must_fix} | {r.unverified} "
            f"| {r.model_usd:.2f} | {notes} |"
        )
    lines += [
        "",
        "Per claim (`-` = not extracted in that run; ⚠️ = differs across runs):",
        "",
        "| Claim (first run's quote) | Found | Depth | Verdict | Wording |",
        "| --- | --- | --- | --- | --- |",
    ]
    for g in groups:
        first = next(r for r in g.rows if r is not None)
        found = f"{g.present()}/{n}" + ("" if g.present() == n else " ⚠️")
        depth = ", ".join(g.values("depth")) + ("" if g.stable("depth") else " ⚠️")
        verdict = ", ".join(g.values("verdict")) + ("" if g.stable("verdict") else " ⚠️")
        same_words = g.stable("text") and g.stable("standalone")
        wording = "same" if same_words else "differs ⚠️"
        lines.append(f"| {_cell(first.text)} | {found} | {depth} | {verdict} | {wording} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def _ignore(event: ProgressEvent) -> None:
    del event


async def review_runs(
    seeded: SeededDocument,
    env: Mapping[str, str],
    *,
    runs: int,
    max_cost: float,
    first_estimate: float,
    registry_factory: Callable[[Mapping[str, str]], AgentRegistry] | None = None,
) -> tuple[list[RunResult], int]:
    """Review ``seeded`` up to ``runs`` times within ``max_cost``; returns results and skips.

    ``registry_factory`` defaults to the real wiring; each run gets a fresh registry.
    """
    from secondread.contracts import SecondReadError
    from secondread.pipeline import run_review
    from secondread.registry import aclose_registry, build_registry_from_env

    factory = registry_factory or build_registry_from_env

    results: list[RunResult] = []
    skipped = 0
    for index in range(runs):
        spent = sum(r.model_usd for r in results)
        dearest = max((r.model_usd for r in results), default=first_estimate)
        if spent + dearest > max_cost:
            skipped += 1
            continue
        registry = factory(env)
        try:
            report = await run_review(seeded.document, seeded.profile, _ignore, registry=registry)
            results.append(run_result(index, seeded, report))
        except SecondReadError as exc:
            results.append(RunResult(index=index, error=f"{type(exc).__name__}: {exc}"[:200]))
        finally:
            await aclose_registry(registry)
    return results, skipped


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m scripts.measure_review_variance")
    parser.add_argument("--doc", default=DEFAULT_DOC, help="seeded document id")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-cost", type=float, default=3.0, help="model dollars, hard stop")
    parser.add_argument("--first-estimate", type=float, default=0.9, help="dollars per review")
    parser.add_argument("--out", type=Path, default=Path("review-variance"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    from secondread.contracts import MissingSetup
    from secondread.registry import resolve_env_config

    args = _parse(argv)
    env_file = Path(".env")
    base = merge_env(load_env_file(env_file) if env_file.is_file() else {}, os.environ)
    env = {k: v for k, v in base.items() if k not in DROPPED_VARS}
    try:
        resolve_env_config(env)
    except MissingSetup as exc:
        print(str(exc), file=sys.stderr)  # names variables, never values
        return 2
    [seeded] = load_dataset(ids=[args.doc])
    runs, skipped = asyncio.run(
        review_runs(
            seeded,
            env,
            runs=args.runs,
            max_cost=args.max_cost,
            first_estimate=args.first_estimate,
        )
    )
    done = [r for r in runs if not r.error]
    groups = group_claims(done)
    data = summarize(done, groups)
    data["skipped_by_cost_cap"] = skipped
    data["failed_runs"] = [r.error for r in runs if r.error]
    report = render_markdown(args.doc, runs, groups, data)
    if skipped:
        report += f"\n{skipped} run(s) skipped by the cost cap.\n"
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {"doc": args.doc, "summary": data, "runs": [asdict(r) for r in runs]}
    (args.out / "review-variance.json").write_text(json.dumps(payload, indent=2) + "\n", "utf-8")
    (args.out / "review-variance.md").write_text(report, "utf-8")
    print(report)
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
