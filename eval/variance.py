"""Where run-to-run variation comes from, and how often two runs agree.

Two runs of a review can reach different verdicts. ``variance`` splits the
cause on fixed claims (taken from a saved run, so extraction is held still):

1. **Judge alone.** Every ``factcheck.judge`` call of a first pass is sent
   again with the same messages. Disagreement here is the verdict model alone.
2. **Model, same retrieval.** The fact-checker runs again with search and
   fetch replayed from the first pass (a query or URL the first pass never saw
   goes to the live provider and is counted). Disagreement here is every model
   step (queries, assessment, judgment) on the same web.
3. **Model and search.** The fact-checker runs again with live search and
   fetch. The extra disagreement over (2) is what search adds.

``run_agreement`` compares two saved runs of the whole pipeline: claims are
matched by span overlap and their verdicts compared.

Costs money: passes 1-3 make real model and search calls (about $3 for the
three smoke documents).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from eval.dataset import SeededDocument
from eval.harness import load_saved_reports
from secondread.agents.factcheck import FactCheckAgent
from secondread.agents.factcheck.prompts import TAG_JUDGE
from secondread.contracts import (
    Budget,
    ClaimLedger,
    ClaimType,
    FetchedPage,
    Fetcher,
    LLMClient,
    LLMResponse,
    Message,
    ModelTier,
    ReviewContext,
    SearchClient,
    SearchResult,
    SetVerdict,
    Usage,
)

FACT_TYPES = (ClaimType.FACTUAL, ClaimType.THESIS, ClaimType.SUPPORTING)


class RecordingSearch:
    """Search wrapper that remembers every query's results."""

    def __init__(self, inner: SearchClient) -> None:
        self.inner = inner
        self.seen: dict[tuple[str, int], list[SearchResult]] = {}

    async def search(self, query: str, *, k: int = 5) -> list[SearchResult]:
        results = await self.inner.search(query, k=k)
        self.seen[(query, k)] = list(results)
        return results


class ReplaySearch:
    """Answers recorded queries from the record; anything else goes live."""

    def __init__(self, record: Mapping[tuple[str, int], list[SearchResult]], live: SearchClient):
        self.record = dict(record)
        self.live = live
        self.misses = 0
        self.live_calls = 0

    async def search(self, query: str, *, k: int = 5) -> list[SearchResult]:
        if (query, k) in self.record:
            return list(self.record[(query, k)])
        self.misses += 1
        self.live_calls += 1
        return await self.live.search(query, k=k)


class RecordingFetcher:
    """Fetch wrapper that remembers every page (or the error)."""

    def __init__(self, inner: Fetcher) -> None:
        self.inner = inner
        self.seen: dict[str, FetchedPage | Exception] = {}

    async def fetch(self, url: str) -> FetchedPage:
        try:
            page = await self.inner.fetch(url)
        except Exception as exc:
            self.seen[url] = exc
            raise
        self.seen[url] = page
        return page


class ReplayFetcher:
    """Serves recorded pages (and re-raises recorded errors); misses go live."""

    def __init__(self, record: Mapping[str, FetchedPage | Exception], live: Fetcher) -> None:
        self.record = dict(record)
        self.live = live
        self.misses = 0

    async def fetch(self, url: str) -> FetchedPage:
        if url in self.record:
            item = self.record[url]
            if isinstance(item, Exception):
                raise item
            return item
        self.misses += 1
        return await self.live.fetch(url)


@dataclass
class JudgeCall:
    messages: list[Message]
    schema: type[BaseModel] | None
    verdict: str | None


class RecordingLLM:
    """``LLMClient`` wrapper: adds up usage and keeps every judge call."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.usage = Usage()
        self.judge_calls: list[JudgeCall] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        schema: type[BaseModel] | None = None,
        model_tier: ModelTier,
        tag: str = "",
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        response = await self.inner.complete(
            messages,
            schema=schema,
            model_tier=model_tier,
            tag=tag,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self.usage = self.usage + response.usage
        if tag == TAG_JUDGE:
            self.judge_calls.append(JudgeCall(list(messages), schema, _verdict_of(response)))
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def _verdict_of(response: LLMResponse) -> str | None:
    value = getattr(response.parsed, "verdict", None)
    return None if value is None else str(value)


def agreement(a: Mapping[str, str], b: Mapping[str, str]) -> tuple[int, int]:
    """``(agreeing, compared)`` over keys both mappings have."""
    shared = [k for k in a if k in b]
    return sum(a[k] == b[k] for k in shared), len(shared)


def _verdicts(updates: Iterable[Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for u in updates:
        if isinstance(u, SetVerdict):
            out[u.claim_id] = u.verdict.value
    return out


@dataclass
class DocVariance:
    doc_id: str
    judge: tuple[int, int] = (0, 0)
    model: tuple[int, int] = (0, 0)
    search: tuple[int, int] = (0, 0)
    replay_misses: int = 0
    disagreements: list[str] = field(default_factory=list)


@dataclass
class VarianceResult:
    docs: list[DocVariance]
    usage: Usage
    search_calls: int

    def total(self, kind: str) -> tuple[int, int]:
        pairs = [getattr(d, kind) for d in self.docs]
        return sum(p[0] for p in pairs), sum(p[1] for p in pairs)


def _ledger_from(report_ledger: ClaimLedger) -> ClaimLedger:
    fresh = ClaimLedger()
    for entry in report_ledger.entries.values():
        fresh.add_claim(entry.claim)
    return fresh


async def _factcheck(
    seeded: SeededDocument,
    ledger: ClaimLedger,
    llm: LLMClient,
    search: SearchClient,
    fetcher: Fetcher,
) -> dict[str, str]:
    ctx = ReviewContext(
        document=seeded.document,
        profile=seeded.profile,
        ledger=ledger,
        llm=llm,
        search=search,
        fetcher=fetcher,
        budget=Budget(),
        emit_progress=lambda _event: None,
    )
    result = await FactCheckAgent().run(ctx)
    return _verdicts(result.ledger_updates)


async def doc_variance(
    seeded: SeededDocument,
    ledger: ClaimLedger,
    llm: LLMClient,
    search: SearchClient,
    fetcher: Fetcher,
) -> tuple[DocVariance, Usage, int]:
    """The three comparisons for one document's fixed claims."""
    recorder = RecordingLLM(llm)
    rec_search, rec_fetch = RecordingSearch(search), RecordingFetcher(fetcher)
    first = await _factcheck(seeded, ledger, recorder, rec_search, rec_fetch)
    searches = len(rec_search.seen)

    # 1. The same judge input, sent again.
    judge_same = 0
    judge_total = 0
    for call in list(recorder.judge_calls):
        if call.verdict is None:
            continue
        again = await recorder.inner.complete(
            call.messages, schema=call.schema, model_tier=ModelTier.MID, tag=TAG_JUDGE
        )
        recorder.usage = recorder.usage + again.usage
        judge_total += 1
        judge_same += _verdict_of(again) == call.verdict

    # 2. Same retrieval, model steps again.
    replay_search = ReplaySearch(rec_search.seen, search)
    replay_fetch = ReplayFetcher(rec_fetch.seen, fetcher)
    replayed = await _factcheck(seeded, ledger, recorder, replay_search, replay_fetch)
    searches += replay_search.live_calls

    # 3. Live search again.
    live_search = RecordingSearch(search)
    fresh = await _factcheck(seeded, ledger, recorder, live_search, fetcher)
    searches += len(live_search.seen)

    out = DocVariance(
        doc_id=seeded.id,
        judge=(judge_same, judge_total),
        model=agreement(first, replayed),
        search=agreement(first, fresh),
        replay_misses=replay_search.misses + replay_fetch.misses,
    )
    texts = {e.claim.id: e.claim.text for e in ledger.entries.values()}
    for cid, verdict in first.items():
        for label, other in (("replay", replayed), ("live", fresh)):
            if cid in other and other[cid] != verdict:
                out.disagreements.append(
                    f"{label}: {verdict} -> {other[cid]}: {texts.get(cid, cid)[:80]}"
                )
    return out, recorder.usage, searches


async def run_variance(
    dataset: Sequence[SeededDocument],
    reports_dir: Path,
    *,
    llm: LLMClient,
    search: SearchClient,
    fetcher: Fetcher,
    pipeline: str = "full",
    on_doc: Callable[[DocVariance, Usage], None] | None = None,
) -> VarianceResult:
    """Run the three comparisons on the claims of a saved run's reports.

    ``on_doc`` is called after each document, so a long run reports as it goes.
    """
    docs: list[DocVariance] = []
    usage = Usage()
    searches = 0
    for name, seeded, repeat, report in load_saved_reports(dataset, reports_dir):
        if name != pipeline or repeat != 0:
            continue
        doc, used, n = await doc_variance(seeded, _ledger_from(report.ledger), llm, search, fetcher)
        docs.append(doc)
        usage = usage + used
        searches += n
        if on_doc is not None:
            on_doc(doc, usage)
    return VarianceResult(docs=docs, usage=usage, search_calls=searches)


# -- two whole runs -------------------------------------------------------------


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0])
    shorter = min(a[1] - a[0], b[1] - b[0])
    return inter / shorter if shorter > 0 and inter > 0 else 0.0


def run_agreement(
    dataset: Sequence[SeededDocument],
    reports_a: Path,
    reports_b: Path,
    *,
    pipeline: str = "full",
    min_overlap: float = 0.5,
) -> tuple[int, int, int]:
    """``(agreeing, matched, unmatched)`` fact-check verdicts between two saved runs.

    Claims are matched across runs by span overlap (at least ``min_overlap`` of
    the shorter span), each claim used once. Claims of one run with no match in
    the other are counted as unmatched (extraction varied).
    """

    def by_doc(path: Path) -> dict[str, list[tuple[tuple[int, int], str]]]:
        out: dict[str, list[tuple[tuple[int, int], str]]] = {}
        for name, seeded, repeat, report in load_saved_reports(dataset, path):
            if name != pipeline or repeat != 0:
                continue
            out[seeded.id] = [
                ((e.claim.span.start, e.claim.span.end), e.verdict.value)
                for e in report.ledger.entries.values()
                if e.claim.type in FACT_TYPES and e.verdict.value != "unchecked"
            ]
        return out

    a, b = by_doc(reports_a), by_doc(reports_b)
    agree = matched = unmatched = 0
    for doc_id in sorted(set(a) & set(b)):
        free = list(b[doc_id])
        for span, verdict in a[doc_id]:
            best = max(free, key=lambda item: _overlap(span, item[0]), default=None)
            if best is None or _overlap(span, best[0]) < min_overlap:
                unmatched += 1
                continue
            free.remove(best)
            matched += 1
            agree += verdict == best[1]
        unmatched += len(free)
    return agree, matched, unmatched


def render_variance(result: VarianceResult) -> str:
    def cell(pair: tuple[int, int]) -> str:
        agree, total = pair
        return f"{agree}/{total} ({agree / total:.0%})" if total else "n/a"

    lines = [
        "| Document | Same judge input | Same retrieval (model) | Live search (model + search) |",
        "|---|---|---|---|",
    ]
    for d in result.docs:
        lines.append(f"| {d.doc_id} | {cell(d.judge)} | {cell(d.model)} | {cell(d.search)} |")
    lines.append(
        f"| all | {cell(result.total('judge'))} | {cell(result.total('model'))} | "
        f"{cell(result.total('search'))} |"
    )
    misses = sum(d.replay_misses for d in result.docs)
    lines.append("")
    lines.append(
        f"Agreement of verdicts with the first pass. Replay misses (new queries or URLs "
        f"sent live): {misses}. Model cost ${result.usage.known_cost_usd:.2f}, "
        f"{result.search_calls} searches."
    )
    for d in result.docs:
        for line in d.disagreements:
            lines.append(f"- {d.doc_id}: {line}")
    return "\n".join(lines) + "\n"
