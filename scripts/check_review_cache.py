"""Real-key check for the review cache (issue #13).

Reviews the smoke draft twice with a fresh review cache and claim store (both
in a temporary folder, as a user's re-review would use them) and checks that
the second review reuses the first one's fact-check work:

- every claim whose first verdict was stored (verified, wrong, or unsupported
  as written) is reused in the second review with the same verdict, and the
  fact-checker does no research for it;
- verdicts of all claims are listed side by side.

The second review's fact-check provider searches and tokens are reported, not
gated: they should be about 0, apart from "could not verify" claims whose
research was cut short or could not read its pages (not stored, so researched
again) and reaction-round re-checks and debates, which always run.

A third review changes one paragraph of the draft (``edited_draft``). It shows
what an edit costs, split by agent; nothing about it is gated except the total.

Planning, structure, the devil's advocate's final case, conflict rules and the
report always run again, so a re-review still costs something.

Usage::

    uv run python -m scripts.check_review_cache [--json PATH]

Needs ``ANTHROPIC_API_KEY`` and ``TAVILY_API_KEY`` (environment or ``.env``).
Uses the product's default models. Costs roughly $1.00-1.50 in model tokens
plus up to 50 searches; the later reviews are skipped if the first costs more
than $1.40, and the check fails over $2.00 in total. Exit status: 0 pass, 1
fail, 2 missing keys or setup. Keys are never printed. A markdown summary is
printed, and appended to ``$GITHUB_STEP_SUMMARY`` when set.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from secondread.cli.envfile import load_env_file, merge_env
from secondread.contracts import (
    AgentName,
    Document,
    Profile,
    Report,
    ResearchAction,
    SearchClient,
    SearchResult,
    Verdict,
)
from secondread.contracts.models import utcnow
from secondread.pipeline import run_review
from secondread.providers.cache import CachingFetcher, CachingSearchClient, VerdictCache
from secondread.registry import (
    CLAIM_REUSE_ENV,
    EXTRACTION_CACHE_ENV,
    REVIEW_CACHE_ENV,
    SEARCH_CACHE_HOURS_ENV,
    VERDICT_CACHE_HOURS_ENV,
    aclose_registry,
    build_registry_from_env,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
KEYS = ("ANTHROPIC_API_KEY", "TAVILY_API_KEY")
SMOKE_DOC = "37-metlife-final"
MAX_FIRST_USD = 1.40
MAX_TOTAL_USD = 2.00
ADDED_SENTENCE = "I still think about that often."
REUSED_MARK = "Reused the verdict"
FACTCHECK = AgentName.FACTCHECK.value


@dataclass
class ReviewRun:
    label: str
    model_usd: float
    priced: bool
    llm_calls: int
    search_budget: int
    """Search calls charged to the job budget (all agents)."""
    provider_searches: int
    """Searches that reached the provider (cache misses, all agents)."""
    cached_searches: int
    provider_fetches: int
    cached_fetches: int
    factcheck_tokens: int
    factcheck_usd: float
    agent_usd: dict[str, float] = field(default_factory=dict)
    """Model cost by agent ("" is the orchestrator's own calls)."""
    factcheck_tags: dict[str, int] = field(default_factory=dict)
    factcheck_provider_searches: int = 0
    """Fact-check searches in this review whose query reached the provider."""


@dataclass
class ClaimLine:
    claim: str
    first: str
    second: str
    status: str
    """reused, re-checked (could not verify), re-checked (unexpected), or new/missing."""


@dataclass
class Outcome:
    runs: list[ReviewRun] = field(default_factory=list)
    claims: list[ClaimLine] = field(default_factory=list)
    stored: int = 0
    reused: int = 0
    mismatched: list[str] = field(default_factory=list)
    not_reused: list[str] = field(default_factory=list)
    rechecked_unverified: int = 0
    passed: bool = False
    reason: str = ""

    @property
    def total_usd(self) -> float:
        return sum(r.model_usd for r in self.runs)


class _Recording:
    """Records the queries that reach the search provider (cache misses)."""

    def __init__(self, inner: SearchClient) -> None:
        self.inner = inner
        self.queries: list[str] = []

    async def search(self, query: str, *, k: int = 5) -> list[SearchResult]:
        self.queries.append(" ".join(query.split()))
        return await self.inner.search(query, k=k)

    async def aclose(self) -> None:
        close = getattr(self.inner, "aclose", None)
        if callable(close):
            await close()


def review_env(base: Mapping[str, str], folder: Path) -> dict[str, str]:
    """``base`` with the review cache and claim store in ``folder`` and the eval-only
    whole-draft cache and fake mode off; cache lifetimes are the product defaults."""
    drop = (
        EXTRACTION_CACHE_ENV,
        "SECONDREAD_FAKE",
        SEARCH_CACHE_HOURS_ENV,
        VERDICT_CACHE_HOURS_ENV,
    )
    env = {k: v for k, v in base.items() if k not in drop}
    env[REVIEW_CACHE_ENV] = str(folder / "review")
    env[CLAIM_REUSE_ENV] = str(folder / "claims")
    return env


def load_smoke_document() -> tuple[Document, Profile]:
    from eval.dataset import load_dataset

    [seeded] = load_dataset(ids=[SMOKE_DOC])
    return seeded.document, seeded.profile


def edited_draft(document: Document) -> Document:
    """``document`` with a sentence added to its longest paragraph."""
    longest = max(document.text.split("\n\n"), key=len)
    edited = f"{longest.rstrip()} {ADDED_SENTENCE}"
    return Document.from_text(
        document.text.replace(longest, edited, 1), source_url=document.source_url
    )


def _new_factcheck_searches(report: Report, since: float) -> list[str]:
    """Queries of fact-check search steps taken in this review (not replayed ones)."""
    out: list[str] = []
    for entry in report.ledger.entries.values():
        for step in entry.research_trail:
            if (
                step.agent == FACTCHECK
                and step.action is ResearchAction.SEARCH
                and step.at.timestamp() >= since
            ):
                out.append(step.input)
    return out


async def review(
    document: Document, profile: Profile, env: Mapping[str, str], label: str
) -> tuple[Report, ReviewRun]:
    registry = build_registry_from_env(env)
    search, fetcher = registry.search, registry.fetcher
    if not isinstance(search, CachingSearchClient) or not isinstance(fetcher, CachingFetcher):
        raise RuntimeError("the review cache is not on")
    recorder = _Recording(search.inner)
    search.inner = recorder
    started = utcnow().timestamp()
    try:
        report = await run_review(document, profile, lambda _event: None, registry=registry)
    finally:
        await aclose_registry(registry)
    usage = report.usage
    lines = [line for line in usage.lines if line.agent == FACTCHECK]
    tags: dict[str, int] = {}
    for line in lines:
        tags[line.tag] = tags.get(line.tag, 0) + line.input_tokens + line.output_tokens
    by_agent: dict[str, float] = {}
    for line in usage.lines:
        by_agent[line.agent] = by_agent.get(line.agent, 0.0) + (line.cost_usd or 0.0)
    fc_queries = _new_factcheck_searches(report, started)
    run = ReviewRun(
        label=label,
        model_usd=usage.known_cost_usd,
        priced=usage.priced,
        llm_calls=usage.llm_calls,
        search_budget=usage.search_calls,
        provider_searches=search.misses,
        cached_searches=search.hits,
        provider_fetches=fetcher.misses,
        cached_fetches=fetcher.hits,
        factcheck_tokens=sum(
            line.input_tokens
            + line.output_tokens
            + line.cache_read_tokens
            + line.cache_write_tokens
            for line in lines
        ),
        factcheck_usd=sum(line.cost_usd or 0.0 for line in lines),
        agent_usd=by_agent,
        factcheck_tags=tags,
        factcheck_provider_searches=sum(
            1 for q in fc_queries if " ".join(q.split()) in recorder.queries
        ),
    )
    return report, run


def _verdicts(report: Report) -> dict[str, tuple[Verdict, bool, bool]]:
    """Claim text -> (verdict, could not verify, reused from the cache)."""
    unverified = {cid for f in report.unverified for cid in f.claim_ids}
    out: dict[str, tuple[Verdict, bool, bool]] = {}
    for entry in report.ledger.entries.values():
        if entry.verdict is Verdict.UNCHECKED and not entry.research_trail:
            continue  # not a fact-checked claim
        reused = any(REUSED_MARK in s.summary for s in entry.research_trail)
        out[entry.claim.text] = (entry.verdict, entry.claim.id in unverified, reused)
    return out


def compare(first: Report, second: Report, outcome: Outcome, stored: set[str]) -> None:
    """Classify each claim. ``stored`` is the text of every claim whose verdict the
    first review stored, read from the cache itself: the report alone cannot tell,
    because a "could not verify" finding merged with another agent's finding on the
    same span is shown under that agent."""
    before, after = _verdicts(first), _verdicts(second)
    for text in sorted(set(before) | set(after) | stored):
        b, a = before.get(text), after.get(text)
        first_label = "-" if b is None else b[0].value + (" (could not verify)" if b[1] else "")
        second_label = "-" if a is None else a[0].value + (" (could not verify)" if a[1] else "")
        if text in stored:
            outcome.stored += 1
            if a is None:
                status = "stored, but not in the second review"
                outcome.not_reused.append(text)
            elif a[2] and (b is None or a[0] is b[0]):
                status = "reused"
                outcome.reused += 1
            elif a[2]:
                status = "reused, verdict differs"
                outcome.mismatched.append(text)
            else:
                status = "re-checked (stored, expected reuse)"
                outcome.not_reused.append(text)
        elif b is None or a is None:
            status = "only in one review"
        elif b[0] is Verdict.UNCHECKED:
            status = "re-checked (unchecked)"
        else:
            status = "re-checked (not stored: could not verify)"
            outcome.rechecked_unverified += 1
        outcome.claims.append(
            ClaimLine(claim=text, first=first_label, second=second_label, status=status)
        )


async def check(base: Mapping[str, str]) -> Outcome:
    outcome = Outcome()
    document, profile = load_smoke_document()
    with tempfile.TemporaryDirectory(prefix="review-cache-") as tmp:
        env = review_env(base, Path(tmp))
        first, run1 = await review(document, profile, env, "first review")
        stored = {
            v.claim for v in VerdictCache(Path(tmp) / "review" / "verdicts").stored() if v.claim
        }
        outcome.runs.append(run1)
        if run1.model_usd > MAX_FIRST_USD:
            outcome.reason = (
                f"first review cost ${run1.model_usd:.3f}, over the ${MAX_FIRST_USD:.2f} "
                "limit; later reviews skipped"
            )
            return outcome
        second, run2 = await review(document, profile, env, "second review")
        outcome.runs.append(run2)
        if outcome.total_usd <= MAX_TOTAL_USD - run2.model_usd:
            _, run3 = await review(edited_draft(document), profile, env, "one paragraph edited")
            outcome.runs.append(run3)
    compare(first, second, outcome, stored)

    if outcome.total_usd > MAX_TOTAL_USD:
        outcome.reason = f"total model cost ${outcome.total_usd:.3f} over ${MAX_TOTAL_USD:.2f}"
    elif outcome.stored == 0:
        outcome.reason = "the first review stored no verdict to reuse"
    elif outcome.mismatched:
        outcome.reason = f"{len(outcome.mismatched)} reused verdict(s) differ from the first review"
    elif outcome.not_reused:
        outcome.reason = f"{len(outcome.not_reused)} stored verdict(s) were not reused"
    else:
        outcome.passed = True
        outcome.reason = (
            f"all {outcome.reused} stored verdicts were reused with the same verdict"
            + (
                f"; {outcome.rechecked_unverified} could-not-verify claim(s) were re-checked "
                "as designed"
                if outcome.rechecked_unverified
                else ""
            )
        )
    return outcome


def markdown(outcome: Outcome) -> str:
    rows = [
        "### Review cache check (issue #13)",
        "",
        f"**{'PASS' if outcome.passed else 'FAIL'}**: {outcome.reason}.",
        "",
        f"- Stored verdicts reused: {outcome.reused} of {outcome.stored}",
        f"- Claims re-checked because no verdict was stored (could not verify): "
        f"{outcome.rechecked_unverified}",
        f"- Model cost: **${outcome.total_usd:.3f}** (cap ${MAX_TOTAL_USD:.2f})",
        "",
        "| Review | Model $ | LLM calls | Provider searches (cached) | Fetches (cached) "
        "| Fact-check tokens | Fact-check $ | Fact-check provider searches |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in outcome.runs:
        rows.append(
            f"| {r.label} | {r.model_usd:.3f}{'' if r.priced else '+'} | {r.llm_calls} "
            f"| {r.provider_searches} ({r.cached_searches}) "
            f"| {r.provider_fetches} ({r.cached_fetches}) "
            f"| {r.factcheck_tokens} | {r.factcheck_usd:.3f} | {r.factcheck_provider_searches} |"
        )
    for r in outcome.runs:
        if r.agent_usd:
            split = ", ".join(
                f"{agent or 'orchestrator'} {usd:.3f}"
                for agent, usd in sorted(r.agent_usd.items(), key=lambda item: -item[1])
            )
            rows += ["", f"Model $ by agent, {r.label}: {split}"]
    if len(outcome.runs) >= 2 and outcome.runs[1].factcheck_tags:
        tags = ", ".join(f"{t}: {n}" for t, n in sorted(outcome.runs[1].factcheck_tags.items()))
        rows += ["", f"Second review fact-check tokens by prompt: {tags}"]
    if outcome.claims:
        rows += [
            "",
            "| Claim | First review | Second review | Status |",
            "| --- | --- | --- | --- |",
        ]
        for line in outcome.claims:
            claim = line.claim if len(line.claim) <= 90 else line.claim[:89] + "…"
            rows.append(f"| {claim} | {line.first} | {line.second} | {line.status} |")
    return "\n".join(rows) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else "")
    parser.add_argument("--json", type=Path, default=None, help="also write the outcome here")
    args = parser.parse_args(argv)

    env_file = REPO_ROOT / ".env"
    base = merge_env(load_env_file(env_file) if env_file.is_file() else {}, os.environ)
    missing = [k for k in KEYS if not (base.get(k) or "").strip()]
    if missing:
        print(f"check_review_cache: needs {', '.join(missing)}", file=sys.stderr)
        return 2

    outcome = asyncio.run(check(base))
    text = markdown(outcome)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text)
    if args.json is not None:
        payload = {**asdict(outcome), "total_usd": outcome.total_usd}
        args.json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return 0 if outcome.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
