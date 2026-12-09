"""Measure why fact-check verdicts vary between runs (issue #20). Measurement only.

For each one-line claim, three measurements, each repeated ``--repeats`` times:

- **search**: the same query sent to the search provider; how often do two
  repeats return a different set of result URLs?
- **model** (search frozen): the real fact-checker on the claim, with every
  search result and fetched page recorded the first time it is seen and
  replayed after that. Only the model can differ between these runs (its
  queries, its reading of the sources, its judgment), so verdict flips here
  are model variance.
- **live**: the real fact-checker with fresh searches and fetches each time.
  Verdict flips here are the total variance a user sees.

Comparing the model and live flip rates splits the variance between the two
causes. Usage::

    uv run python -m scripts.measure_variance --out variance-results --max-cost 2

Needs ``ANTHROPIC_API_KEY`` and a search key (``TAVILY_API_KEY``), from the
environment or ``.env``. Writes ``variance.json`` (raw data) and
``variance.md`` (summary) to ``--out``. Stops starting new runs once the
model cost nears ``--max-cost`` dollars. Keys are never printed.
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

from secondread.agents.factcheck import FactCheckAgent
from secondread.cli.envfile import load_env_file, merge_env
from secondread.contracts import (
    Budget,
    Claim,
    ClaimLedger,
    ClaimType,
    Document,
    FetchedPage,
    Fetcher,
    FetchError,
    LLMClient,
    Profile,
    ProgressEvent,
    ReviewContext,
    SearchClient,
    SearchResult,
    SecondReadError,
    SetVerdict,
    Span,
    Usage,
)

CLAIMS: tuple[tuple[str, str], ...] = (
    ("true", "The Eiffel Tower in Paris was completed in 1889."),
    ("true", "The Apollo 11 mission landed on the Moon in July 1969."),
    ("true", "Canberra is the capital of Australia."),
    ("false", "Mount Kilimanjaro is the tallest mountain in Europe."),
    ("false", "The Great Wall of China is visible from the Moon with the naked eye."),
    ("borderline", "Python is the most popular programming language in the world."),
    ("borderline", "Coffee is the second most traded commodity in the world after oil."),
    ("borderline", "Roughly 70 percent of the Earth's surface is covered by oceans."),
)
"""(expected kind, claim). Kind is a label for the report, not an answer key."""

SEARCH_K = 5
"""Results per query, as the fact-checker asks for (``research.SEARCH_K``)."""

RUN_BUDGET = Budget(max_tokens=80_000, max_search_calls=8, max_seconds=240.0)
"""Per fact-check run: far more than one claim needs, so budget never decides."""

ERROR = "error"
"""Verdict recorded for a run a provider failure stopped; excluded from the rates."""

RUN_COST_ALLOWANCE = 0.10
"""Dollars kept back per run in flight, so concurrent runs cannot overshoot the cap."""


# ---------------------------------------------------------------------------
# Recording search and fetch
# ---------------------------------------------------------------------------


class FrozenSearch:
    """Search that answers each (query, k) live once, then replays the answer."""

    def __init__(self, inner: SearchClient, store: dict[str, list[SearchResult]]) -> None:
        self._inner = inner
        self.store = store
        self.live_calls = 0

    async def search(self, query: str, *, k: int = 10) -> list[SearchResult]:
        key = f"{k}\x00{query}"
        if key not in self.store:
            self.live_calls += 1
            self.store[key] = await self._inner.search(query, k=k)
        return list(self.store[key])


class FrozenFetcher:
    """Fetcher that fetches each URL live once, then replays the page or the error."""

    def __init__(self, inner: Fetcher, store: dict[str, FetchedPage | str]) -> None:
        self._inner = inner
        self.store = store
        self.live_calls = 0

    async def fetch(self, url: str) -> FetchedPage:
        if url not in self.store:
            self.live_calls += 1
            try:
                self.store[url] = await self._inner.fetch(url)
            except FetchError as exc:
                self.store[url] = str(exc) or "fetch failed"
        value = self.store[url]
        if isinstance(value, str):
            raise FetchError(value)
        return value


class CountingSearch:
    """Live search that counts calls (for the cost log)."""

    def __init__(self, inner: SearchClient) -> None:
        self._inner = inner
        self.live_calls = 0

    async def search(self, query: str, *, k: int = 10) -> list[SearchResult]:
        self.live_calls += 1
        return await self._inner.search(query, k=k)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class ClaimResult:
    kind: str
    claim: str
    search_urls: list[list[str]] = field(default_factory=list)
    model_verdicts: list[str] = field(default_factory=list)
    live_verdicts: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class Spend:
    """Running totals, shared by every run."""

    model_usd: float = 0.0
    priced: bool = True
    llm_calls: int = 0
    search_calls: int = 0
    fetch_calls: int = 0
    skipped_runs: int = 0

    def add(self, usage: Usage, *, searches: int, fetches: int) -> None:
        self.model_usd += usage.known_cost_usd
        self.priced = self.priced and usage.priced
        self.llm_calls += usage.llm_calls
        self.search_calls += searches
        self.fetch_calls += fetches


def pair_disagreement(values: Sequence[object]) -> tuple[int, int]:
    """(pairs that differ, pairs) over every pair of repeats, errors left out."""
    pairs = list(combinations([v for v in values if v != ERROR], 2))
    return sum(1 for a, b in pairs if a != b), len(pairs)


def rate(results: Sequence[ClaimResult], pick: Callable[[ClaimResult], Sequence[object]]) -> float:
    """Pooled pairwise disagreement rate over all claims (0.0 when no pairs)."""
    differ = total = 0
    for result in results:
        d, n = pair_disagreement(pick(result))
        differ, total = differ + d, total + n
    return differ / total if total else 0.0


def search_sets(result: ClaimResult) -> list[frozenset[str]]:
    return [frozenset(urls) for urls in result.search_urls]


def flipped(verdicts: Sequence[str]) -> bool:
    return len({v for v in verdicts if v != ERROR}) > 1


def errored(results: Sequence[ClaimResult]) -> int:
    """Fact-check runs a provider failure stopped."""
    return sum((r.model_verdicts + r.live_verdicts).count(ERROR) for r in results)


# ---------------------------------------------------------------------------
# One fact-check run
# ---------------------------------------------------------------------------


def _ignore(event: ProgressEvent) -> None:
    del event


def claim_context(
    text: str, llm: LLMClient, search: SearchClient, fetcher: Fetcher
) -> tuple[ReviewContext, str]:
    """A review context holding one factual claim that spans the whole document."""
    doc = Document.from_text(text)
    claim = Claim(
        text=text, span=Span(start=0, end=len(text)), type=ClaimType.FACTUAL, importance=0.8
    )
    ledger = ClaimLedger()
    ledger.add_claim(claim)
    ctx = ReviewContext(
        document=doc,
        profile=Profile.OPINION,
        ledger=ledger,
        llm=llm,
        search=search,
        fetcher=fetcher,
        budget=RUN_BUDGET,
        emit_progress=_ignore,
    )
    return ctx, claim.id


async def factcheck_once(
    agent: FactCheckAgent, text: str, llm: LLMClient, search: SearchClient, fetcher: Fetcher
) -> tuple[str, Usage]:
    """The verdict the real fact-checker gives ``text``, and what it used."""
    ctx, claim_id = claim_context(text, llm, search, fetcher)
    result = await agent.run(ctx)
    verdict = "unchecked"
    for update in result.ledger_updates:
        if isinstance(update, SetVerdict) and update.claim_id == claim_id:
            verdict = update.verdict.value
    if result.error and verdict == "unchecked":
        # A provider failure, not a judgment: kept out of the agreement rates.
        verdict = ERROR
    return verdict, result.usage


# ---------------------------------------------------------------------------
# The measurement
# ---------------------------------------------------------------------------


@dataclass
class Providers:
    """The real clients every run shares, and the fact-checker as a review sets it up."""

    llm: LLMClient
    search: SearchClient
    fetcher: Fetcher
    agent: FactCheckAgent


class Measurement:
    def __init__(self, providers: Providers, *, repeats: int, max_cost: float) -> None:
        self.p = providers
        self.repeats = repeats
        self.max_cost = max_cost
        self.spend = Spend()
        self._lock = asyncio.Lock()
        self._in_flight = 0

    async def _reserve(self) -> bool:
        async with self._lock:
            projected = self.spend.model_usd + RUN_COST_ALLOWANCE * (self._in_flight + 1)
            if projected > self.max_cost:
                self.spend.skipped_runs += 1
                return False
            self._in_flight += 1
            return True

    async def _release(self, usage: Usage, *, searches: int, fetches: int) -> None:
        async with self._lock:
            self._in_flight -= 1
            self.spend.add(usage, searches=searches, fetches=fetches)

    async def _run(self, result: ClaimResult, search: SearchClient, fetcher: Fetcher) -> str | None:
        if not await self._reserve():
            return None
        usage = Usage()
        try:
            verdict, usage = await factcheck_once(
                self.p.agent, result.claim, self.p.llm, search, fetcher
            )
        except SecondReadError as exc:
            result.errors.append(type(exc).__name__)
            verdict = ERROR
        finally:
            searches = getattr(search, "live_calls", 0)
            fetches = getattr(fetcher, "live_calls", 0)
            await self._release(usage, searches=searches, fetches=fetches)
        return verdict

    async def claim(self, kind: str, text: str) -> ClaimResult:
        result = ClaimResult(kind=kind, claim=text)
        # 1. Search alone: the claim text as the query, as a non-deep check sends it.
        counting = CountingSearch(self.p.search)
        for _ in range(self.repeats):
            try:
                hits = await counting.search(text, k=SEARCH_K)
                result.search_urls.append([h.url for h in hits])
            except SecondReadError as exc:
                result.errors.append(f"search: {type(exc).__name__}")
        async with self._lock:
            self.spend.search_calls += counting.live_calls
        # 2. Model alone: search and fetch frozen across this claim's repeats.
        search_store: dict[str, list[SearchResult]] = {}
        page_store: dict[str, FetchedPage | str] = {}
        for _ in range(self.repeats):
            frozen_search = FrozenSearch(self.p.search, search_store)
            frozen_fetch = FrozenFetcher(self.p.fetcher, page_store)
            verdict = await self._run(result, frozen_search, frozen_fetch)
            if verdict is not None:
                result.model_verdicts.append(verdict)
        # 3. Live: fresh search and fetch every time.
        for _ in range(self.repeats):
            live_search = CountingSearch(self.p.search)
            live_fetch = FrozenFetcher(self.p.fetcher, {})  # counts; fresh store per run
            verdict = await self._run(result, live_search, live_fetch)
            if verdict is not None:
                result.live_verdicts.append(verdict)
        return result

    async def all(self, claims: Sequence[tuple[str, str]], concurrency: int) -> list[ClaimResult]:
        gate = asyncio.Semaphore(max(1, concurrency))

        async def one(kind: str, text: str) -> ClaimResult:
            async with gate:
                return await self.claim(kind, text)

        return list(await asyncio.gather(*(one(k, t) for k, t in claims)))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def summary(results: Sequence[ClaimResult], spend: Spend, *, model: str) -> dict[str, object]:
    return {
        "search_disagreement": rate(results, search_sets),
        "model_disagreement": rate(results, lambda r: r.model_verdicts),
        "live_disagreement": rate(results, lambda r: r.live_verdicts),
        "model_flipped": [r.claim for r in results if flipped(r.model_verdicts)],
        "live_flipped": [r.claim for r in results if flipped(r.live_verdicts)],
        "search_changed": [r.claim for r in results if len(set(search_sets(r))) > 1],
        "errored_runs": errored(results),
        "search_errors": sum(1 for r in results for e in r.errors if e.startswith("search:")),
        "judge_model": model,
        "spend": asdict(spend),
    }


def render_markdown(results: Sequence[ClaimResult], data: Mapping[str, object]) -> str:
    spend = data["spend"]
    assert isinstance(spend, dict)
    cost = f"${spend['model_usd']:.3f}" + ("" if spend["priced"] else " (lower bound)")
    lines = [
        "### Verdict variance (issue #20)",
        "",
        "Pairwise disagreement over repeats (0% = every repeat agrees):",
        "",
        "| Measurement | Rate |",
        "| --- | --- |",
        f"| Search: same query, different result set | {data['search_disagreement']:.0%} |",
        f"| Model: frozen search, verdict differs | {data['model_disagreement']:.0%} |",
        f"| Live: fresh search, verdict differs | {data['live_disagreement']:.0%} |",
        "",
        f"Fact-check model tier: `{data['judge_model']}`. Cost: model {cost}, "
        f"{spend['search_calls']} search calls, {spend['fetch_calls']} fetches, "
        f"{spend['llm_calls']} LLM calls; {spend['skipped_runs']} run(s) skipped by the cost cap.",
        f"Runs stopped by a provider error (left out of the rates): {data['errored_runs']} "
        f"fact-check, {data['search_errors']} raw search.",
        "",
        "| Kind | Claim | Search sets | Model (frozen) | Live |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in results:
        sets = len(set(search_sets(r)))
        model = ", ".join(r.model_verdicts) + (" ⚠️" if flipped(r.model_verdicts) else "")
        live = ", ".join(r.live_verdicts) + (" ⚠️" if flipped(r.live_verdicts) else "")
        lines.append(f"| {r.kind} | {r.claim} | {sets} distinct | {model} | {live} |")
    errors = [f"{r.claim}: {', '.join(r.errors)}" for r in results if r.errors]
    if errors:
        lines += ["", "Errors:", *(f"- {e}" for e in errors)]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m scripts.measure_variance")
    parser.add_argument("--out", type=Path, default=Path("variance-results"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-cost", type=float, default=2.0, help="model dollars, hard stop")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=len(CLAIMS), help="first N claims only")
    return parser.parse_args(argv)


async def measure(
    args: argparse.Namespace, env: Mapping[str, str]
) -> tuple[list[ClaimResult], dict[str, object]] | None:
    """Run the measurement; None when keys are missing (reported on stderr)."""
    from secondread.contracts import MissingSetup, ModelTier
    from secondread.providers.llm.config import DEFAULT_ANTHROPIC_MODELS
    from secondread.registry import (
        aclose_registry,
        build_registry_from_env,
        resolve_env_config,
    )

    try:
        config = resolve_env_config(env)
        registry = build_registry_from_env(env)
    except MissingSetup as exc:
        print(str(exc), file=sys.stderr)  # names variables, never values
        return None
    model = config.models.get(ModelTier.MID, DEFAULT_ANTHROPIC_MODELS[ModelTier.MID])
    providers = Providers(
        llm=registry.llm,
        search=registry.search,
        fetcher=registry.fetcher,
        agent=FactCheckAgent(
            memory_first=config.memory_first, check_citations=config.check_citations
        ),
    )
    measurement = Measurement(providers, repeats=args.repeats, max_cost=args.max_cost)
    try:
        results = await measurement.all(CLAIMS[: args.limit], args.concurrency)
    finally:
        await aclose_registry(registry)
    return results, summary(results, measurement.spend, model=model)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse(argv)
    env_file = Path(".env")
    env = merge_env(load_env_file(env_file) if env_file.is_file() else {}, os.environ)
    outcome = asyncio.run(measure(args, env))
    if outcome is None:
        return 2
    results, data = outcome
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {"summary": data, "claims": [asdict(r) for r in results]}
    (args.out / "variance.json").write_text(json.dumps(payload, indent=2) + "\n", "utf-8")
    report = render_markdown(results, data)
    (args.out / "variance.md").write_text(report, "utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
