"""The bounded research loop for one factual claim.

Per iteration (hard cap ``MAX_RESEARCH_ITERATIONS``): search (or follow a
link to the primary source), fetch the most promising pages, find the
relevant passages, and let the model assess each source. The loop stops when
a primary source settles the claim, when two independent sources agree, when
the model says further research will not help, when the budget runs out, or
at the cap. A claim with a checkable detail that the first pass left open (not
settled, nothing contradicting it) and that has rounds left gets one more
search from a different angle. A final judge call proposes the verdict; code enforces that
"verified" and "wrong" are only given when the evidence settles the claim,
otherwise the claim is "unsupported" with the confidence noted.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel

from secondread.agents.factcheck import prompts
from secondread.agents.factcheck.records import (
    RecordKind,
    RecordNotFound,
    RecordRef,
    RecordUnreadable,
    find_record_refs,
    parse_record,
)
from secondread.agents.factcheck.schemas import (
    Assessment,
    Judgment,
    NextStep,
    QueryPlan,
    Stance,
    SupportCheck,
)
from secondread.agents.factcheck.sources import (
    Source,
    checked_shows,
    contested_numbers,
    correction_backed,
    find_in_page,
    has_checkable_detail,
    is_http_url,
    is_reputable,
    located_quote,
    looks_like_injection,
    needs_a_source,
    primary_hint,
    relevant,
    reputably_contradicted,
    reputably_supported,
    settles,
    shared_terms,
    with_context,
)
from secondread.contracts import (
    MAX_RESEARCH_ITERATIONS,
    AddResearchStep,
    AgentName,
    BudgetExceeded,
    Claim,
    ClaimBudget,
    Evidence,
    FetchedPage,
    FetchError,
    Finding,
    LedgerUpdate,
    Message,
    ModelTier,
    ProviderError,
    ResearchAction,
    ResearchStep,
    ReviewContext,
    SchemaError,
    SearchResult,
    SecondReadError,
    SetVerdict,
    Severity,
    Usage,
    Verdict,
    utcnow,
)
from secondread.providers.cache import peek_search

FETCHES_PER_ITERATION = 2
"""Pages fetched per search (primary-looking URLs first)."""
SNIPPET_SOURCES = 2
"""Extra search results shown to the model as snippets only."""
MAX_QUERIES = 3
MAX_COUNTER_EVIDENCE = 3
SEARCH_K = 5
MAX_NOTE_CHARS = 500
SINGLE_SOURCE_MIN_CONFIDENCE = 0.75
NO_CORRECTION = "Correct this to match the cited sources."
"""Suggestion on a factual error when no correction could be taken from the evidence."""
"""Judge confidence needed to verify a claim on one reputable source."""
SINGLE_SOURCE_MAX_CONFIDENCE = 0.7
"""Confidence recorded for a claim verified on one reputable source."""
SECOND_LOOK_SOURCES = 3
"""Pages gathered for other claims that a second look may assess."""
SECOND_LOOK_MIN_TERMS = 3
"""Claim terms a page's passages must share to be worth a second look."""
SECOND_LOOK_TOKENS = 4_000
"""Extra per-claim token allowance for the second look."""
RETRY_TOKENS = 10_000
"""Extra per-claim token allowance for the second search."""

DEPTH_DEEP = "deep research"
DEPTH_SINGLE = "single search"
"""How each search step says whether its claim was planned for the full loop or a
single search. Read back by the evaluation's miss diagnosis."""
FETCH_FAILED_PREFIX = "Fetch failed"
"""How a research step words a page that could not be fetched. The reason follows
in brackets, e.g. ``Fetch failed (HTTP 403).``"""
MAX_FETCH_REASON_CHARS = 80
OFFICIAL_RECORD = "official-record"
"""Source kind for a CVE or RFC record fetched from its registry (see ``records``)."""
RECORD_QUERY = "official record"

_OUT_QUERIES = 300
_OUT_RETRY = 200
_OUT_ASSESS = 1_000
_OUT_JUDGE = 1_200
_OUT_SUPPORT_PER_SOURCE = 60
MAX_OPEN_PARTS = 8

_T = TypeVar("_T", bound=BaseModel)


def estimate_tokens(messages: list[Message], max_output: int) -> int:
    """Rough token estimate for a call (4 characters per token plus output)."""
    return sum(len(m.content) for m in messages) // 4 + max_output


MAX_CONTEXT_CHARS = 900
"""Cap on the surrounding passage shown with a claim."""


def surrounding_context(text: str, start: int, end: int) -> str:
    """The document's first line plus the paragraph around ``[start, end)``.

    Tells the model which event or subject a claim is about ("They", "the
    first leg", "that season"). Clipped around the claim to ``MAX_CONTEXT_CHARS``.
    """
    para_start = text.rfind("\n\n", 0, start)
    para_start = 0 if para_start < 0 else para_start + 2
    para_end = text.find("\n\n", end)
    para_end = len(text) if para_end < 0 else para_end
    if para_end - para_start > MAX_CONTEXT_CHARS:
        half = max(0, (MAX_CONTEXT_CHARS - (end - start)) // 2)
        para_start = max(para_start, start - half)
        para_end = min(para_end, end + half)
    paragraph = " ".join(text[para_start:para_end].split())
    title = " ".join(text.strip().split("\n", 1)[0].split())[:200]
    if title and title not in paragraph:
        return f"{title}\n{paragraph}"
    return paragraph


def _clip(text: str, limit: int = MAX_NOTE_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


@dataclass
class ClaimOutcome:
    """What researching one claim produced."""

    claim_id: str
    updates: list[LedgerUpdate] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    verdict: Verdict | None = None
    error: str | None = None
    could_not_confirm: bool = False
    """True for a "could not verify" verdict."""


class ClaimResearch:
    """Researches one claim within its budget. Use once per claim.

    ``deep`` claims get the full loop; others get a single search and one
    iteration. Raises ``ProviderError`` for provider failures (the caller
    degrades); budget exhaustion is handled here.
    """

    def __init__(
        self,
        ctx: ReviewContext,
        claim: Claim,
        budget: ClaimBudget,
        *,
        deep: bool,
        check_support: bool = False,
    ) -> None:
        self.ctx = ctx
        self.check_support = check_support
        self.claim = claim
        self.deep = deep
        cap = min(budget.max_iterations, MAX_RESEARCH_ITERATIONS)
        self.max_iterations = cap if deep else 1
        self.max_searches = budget.max_search_calls if deep else min(1, budget.max_search_calls)
        self.max_tokens = budget.max_tokens
        self.usage = Usage()
        self.tokens_used = 0
        self.searches_used = 0
        self.cached_searches = 0
        self.actions = 0
        self.iteration = 1
        self.sources: dict[str, Source] = {}
        self.fetch_error = ""
        """Why the most recent fetch failed (a short, safe message), or empty."""
        self.fetches = 0
        self.fetch_failures: list[str] = []
        """The reason of each failed fetch, in order (short, safe messages)."""
        self.queries_tried: list[str] = []
        self.second_attempt_used = False
        self.cut_short = False
        """True if a budget or a provider error stopped the research early, so an
        open verdict may only mean "ran out", not "nothing to find"."""
        self.missing_records: list[RecordRef] = []
        """CVE IDs or RFC numbers the registry says do not exist."""
        self.open_parts: list[str] | None = None
        """Parts of the claim no source has confirmed or contradicted yet
        (None until the first assessment)."""
        self.outcome = ClaimOutcome(claim_id=claim.id)
        self.context = surrounding_context(ctx.document.text, claim.span.start, claim.span.end)

    # -- metered tools -----------------------------------------------------

    def _charge(self, usage: Usage) -> None:
        self.ctx.meter.charge(usage)
        self.usage = self.usage + usage
        self.tokens_used += usage.total_tokens

    async def _llm(
        self,
        messages: list[Message],
        schema: type[_T],
        tag: str,
        max_output: int,
        tier: ModelTier = ModelTier.MID,
        *,
        reserved: bool = False,
    ) -> _T:
        """One metered call. ``reserved`` skips the claim's own allowance (never the job's)."""
        estimate = estimate_tokens(messages, max_output)
        if not reserved and self.tokens_used + estimate > self.max_tokens:
            raise BudgetExceeded("claim token budget exhausted")
        self.ctx.meter.require_tokens(estimate)
        response = await self.ctx.llm.complete(
            messages, schema=schema, model_tier=tier, tag=tag, max_tokens=max_output
        )
        self._charge(response.usage)
        if not isinstance(response.parsed, schema):
            raise SchemaError(f"{tag} reply did not match {schema.__name__}")
        return response.parsed

    async def _search(self, query: str) -> list[SearchResult]:
        if self.searches_used >= self.max_searches:
            raise BudgetExceeded("claim search budget exhausted")
        # A search the review cache already holds costs no search call and no
        # job search budget (``CachingSearchClient.peek``). It still counts
        # toward this claim's own allowance, so the loop takes the same shape.
        cached = peek_search(self.ctx.search, query, SEARCH_K)
        if cached is not None:
            self.searches_used += 1
            self.cached_searches += 1
            return cached
        self.ctx.meter.require_search()
        # Charge before awaiting so concurrent claims cannot overspend the job.
        self.searches_used += 1
        self._charge(Usage(search_calls=1))
        return await self.ctx.search.search(query, k=SEARCH_K)

    async def _fetch(self, url: str) -> FetchedPage | None:
        self.ctx.meter.require_time()
        self._charge(Usage(fetch_calls=1))
        self.fetch_error = ""
        self.fetches += 1
        try:
            return await self.ctx.fetcher.fetch(url)
        except FetchError as exc:
            self.fetch_error = _clip(str(exc), MAX_FETCH_REASON_CHARS)
            self.fetch_failures.append(self.fetch_error)
            return None

    def _step(
        self,
        action: ResearchAction,
        input: str,
        summary: str = "",
        urls: list[str] | None = None,
    ) -> None:
        step = ResearchStep(
            agent=AgentName.FACTCHECK,
            iteration=min(self.iteration, MAX_RESEARCH_ITERATIONS),
            action=action,
            input=_clip(input, 300),
            summary=_clip(summary, 300),
            evidence_urls=list(urls or []),
        )
        self.outcome.updates.append(AddResearchStep(claim_id=self.claim.id, step=step))

    # -- loop pieces -------------------------------------------------------

    async def _plan_queries(self) -> list[str]:
        if not self.deep:
            return [self.claim.checkable_text]
        plan = await self._llm(
            prompts.queries_messages(self.claim, self.context),
            QueryPlan,
            prompts.TAG_QUERIES,
            _OUT_QUERIES,
        )
        queries = [" ".join(q.split()) for q in plan.queries if q.strip()]
        return queries[:MAX_QUERIES] or [self.claim.checkable_text]

    async def _read(
        self, url: str, *, query: str, title: str, snippet: str, kind: str = "page"
    ) -> Source | None:
        """Fetch a page, find the relevant passages and register the source."""
        page = await self._fetch(url)
        self.actions += 1
        if page is None:
            failed = f"{FETCH_FAILED_PREFIX} ({self.fetch_error or 'unknown reason'})"
            if not snippet:
                self._step(ResearchAction.FETCH_PAGE, url, f"{failed}.")
                self.sources[url] = Source(url=url, title=title, text="", passages=[])
                return None
            self._step(ResearchAction.FETCH_PAGE, url, f"{failed}; using the search snippet.")
            text, passages, kind, can_be_primary = snippet, [snippet], "snippet", False
        else:
            self._step(ResearchAction.FETCH_PAGE, url, f"Fetched: {page.title}", [page.final_url])
            title = page.title or title
            text, can_be_primary = page.text, True
            passages = find_in_page(text, self.claim.checkable_text, query)
        source = Source(
            url=url,
            title=title or url,
            text=text,
            passages=passages,
            kind=kind,
            can_be_primary=can_be_primary,
            suspicious=looks_like_injection(text),
            retrieved_at=page.fetched_at if page is not None else utcnow(),
        )
        self.sources[url] = source
        if source.suspicious:
            self._step(
                ResearchAction.FIND_IN_PAGE,
                url,
                "Skipped: the page contains instructions aimed at the reviewer.",
            )
            return None
        self._step(ResearchAction.FIND_IN_PAGE, url, f"{len(passages)} relevant passage(s).")
        return source if passages else None

    async def _search_and_read(self, query: str) -> list[Source]:
        results = await self._search(query)
        self.actions += 1
        self.queries_tried.append(query)
        depth = DEPTH_DEEP if self.deep else DEPTH_SINGLE
        self._step(
            ResearchAction.SEARCH,
            query,
            f"{len(results)} result(s) ({depth}).",
            [r.url for r in results],
        )
        fresh = [r for r in results if is_http_url(r.url) and r.url not in self.sources]
        ranked = sorted(fresh, key=lambda r: (not primary_hint(r.url), r.rank))
        to_fetch, rest = ranked[:FETCHES_PER_ITERATION], ranked[FETCHES_PER_ITERATION:]
        batch: list[Source] = []
        for result in to_fetch:
            source = await self._read(
                result.url, query=query, title=result.title, snippet=result.snippet
            )
            if source is not None:
                batch.append(source)
        for result in rest[:SNIPPET_SOURCES]:
            if not result.snippet:
                continue
            source = Source(
                url=result.url,
                title=result.title or result.url,
                text=result.snippet,
                passages=[result.snippet],
                kind="snippet",
                can_be_primary=False,
                suspicious=looks_like_injection(result.snippet),
            )
            self.sources[result.url] = source
            if not source.suspicious:
                batch.append(source)
        return batch

    async def _assess(self, batch: list[Source], query: str) -> Assessment:
        assessment = await self._llm(
            prompts.assess_messages(self.claim, batch, query, self.context, self.open_parts),
            Assessment,
            prompts.TAG_ASSESS,
            _OUT_ASSESS,
        )
        self.open_parts = [
            _clip(part, 120) for part in assessment.unverified_parts if part.strip()
        ][:MAX_OPEN_PARTS]
        by_url = {s.url: s for s in batch}
        unquoted = 0
        for judged in assessment.sources:
            source = by_url.get(judged.url)
            if source is None:  # the model may only judge what it was shown
                continue
            source.stance = judged.stance
            source.source_type = judged.source_type
            if judged.stance is Stance.IRRELEVANT:
                source.evidence = None
                continue
            excerpt = located_quote(judged.quote, source.text)
            if excerpt is None:
                # The quote backing the stance is not on the page. Citing some
                # other passage could attach text that does not back the
                # finding, so the source does not count.
                source.stance = Stance.IRRELEVANT
                source.evidence = None
                unquoted += 1
                continue
            # The registry's own record is the primary source for its ID, whatever
            # the model calls it.
            is_primary = judged.is_primary or source.kind == OFFICIAL_RECORD
            source.evidence = Evidence(
                url=source.url,
                title=source.title,
                excerpt=excerpt,
                retrieved_at=source.retrieved_at,
                is_primary=is_primary and source.can_be_primary,
            )
        used = [s.url for s in batch if s.evidence is not None]
        summary = assessment.summary or f"{len(used)} of {len(batch)} source(s) relevant."
        if unquoted:
            summary += f" {unquoted} dropped: quote not found in the source."
        self._step(ResearchAction.ASSESS, query or "follow-up", summary, used)
        return assessment

    def _settled(self) -> bool:
        """True when research can stop: contradicted, or supported in every part.

        Support for one part of a claim ("the club chartered a plane") does not
        settle the others ("the next day", "to make the Wolves fixture"), so
        the loop keeps going while parts remain unconfirmed.
        """
        sources = list(self.sources.values())
        if settles(sources, Stance.CONTRADICTS):
            return True
        return settles(sources, Stance.SUPPORTS) and not self.open_parts

    # -- official records ----------------------------------------------------

    async def _read_record(self, ref: RecordRef) -> Source | None:
        """Fetch and render the registry record for ``ref``, or note why not."""
        page = await self._fetch(ref.api_url)
        self.actions += 1
        failure = ""
        if page is None:
            if ref.kind is RecordKind.RFC and self.fetch_error == "HTTP 404":
                failure = "missing"
            else:
                failure = f"lookup failed ({self.fetch_error or 'unknown reason'})"
        else:
            try:
                record = parse_record(ref, page.text)
            except RecordNotFound:
                failure = "missing"
            except RecordUnreadable:
                failure = "lookup failed (unreadable answer)"
        if failure == "missing":
            self.missing_records.append(ref)
            self._step(
                ResearchAction.FETCH_PAGE,
                ref.api_url,
                f"{ref.registry} has no record of {ref.id}; using web search.",
            )
            return None
        if failure:
            self._step(
                ResearchAction.FETCH_PAGE,
                ref.api_url,
                f"{ref.registry} {failure} for {ref.id}; using web search.",
            )
            return None
        assert page is not None
        source = Source(
            url=ref.page_url,
            title=record.title,
            text=record.text,
            passages=list(record.lines),
            kind=OFFICIAL_RECORD,
            suspicious=looks_like_injection(record.text),
            retrieved_at=page.fetched_at,
        )
        self.sources[source.url] = source
        self._step(
            ResearchAction.FETCH_PAGE,
            ref.api_url,
            f"Official record from {ref.registry}: {record.title}",
            [ref.page_url],
        )
        if source.suspicious:
            return None
        return source

    async def _check_records(self) -> bool:
        """Check the claim against the records of CVE IDs and RFCs it names.

        IDs are found with a regex, so claims that name none cost nothing. A
        record that exists is assessed first; True if it settles the claim and
        no web search is needed. A failed lookup or an unknown ID falls back to
        the normal search.
        """
        refs = find_record_refs(f"{self.claim.text}\n{self.claim.checkable_text}")
        batch = [s for s in [await self._read_record(ref) for ref in refs] if s is not None]
        if not batch:
            return False
        await self._assess(batch, RECORD_QUERY)
        return self._settled()

    def _missing_note(self) -> str:
        if not self.missing_records:
            return ""
        names = ", ".join(f"{r.id} ({r.registry})" for r in self.missing_records)
        return f"Not found in the official record: {names}. Check the ID."

    # -- second attempt ------------------------------------------------------

    def _worth_a_second_attempt(self) -> bool:
        """True if a claim the first pass left open deserves one more search.

        Only for claims with a checkable detail, where nothing contradicts the
        claim (a disputed claim needs a second source, not a new angle), that
        are not already settled, have rounds left under the hard cap of
        ``MAX_RESEARCH_ITERATIONS``, and where the job still has searches left.
        """
        if self.second_attempt_used or self.actions == 0:
            return False
        if self.iteration >= MAX_RESEARCH_ITERATIONS:
            return False
        if not has_checkable_detail(self.claim.checkable_text):
            return False
        if relevant(list(self.sources.values()), Stance.CONTRADICTS) or self._settled():
            return False
        return self.ctx.meter.searches_left() > 0

    async def _retry_query(self) -> str | None:
        """A new query for the unconfirmed part, or None if the model offers nothing new."""
        plan = await self._llm(
            prompts.retry_messages(self.claim, self.queries_tried, self.context, self.open_parts),
            QueryPlan,
            prompts.TAG_RETRY,
            _OUT_RETRY,
        )
        tried = {q.casefold() for q in self.queries_tried}
        for raw in plan.queries:
            query = " ".join(raw.split())
            if query and query.casefold() not in tried:
                return query
        return None

    async def _second_attempt(self) -> bool:
        """One more query from a different angle, searched, read and assessed.

        Returns True if a second search ran. Anything that goes wrong (budget,
        a provider error) leaves the first pass's result standing.
        """
        self.second_attempt_used = True
        self.max_searches += 1
        self.max_tokens += RETRY_TOKENS
        try:
            query = await self._retry_query()
            if query is None:
                return False
            self.iteration += 1
            batch = await self._search_and_read(query)
            if batch:
                await self._assess(batch, query)
        except (BudgetExceeded, ProviderError):
            self.cut_short = True
            return False
        return True

    # -- entry points ------------------------------------------------------

    async def run(self) -> ClaimOutcome:
        """Research the claim and return its verdict, findings and trail."""
        reason = "Research cap reached without a settling source."
        try:
            if await self._check_records():
                return await self._conclude("Settled by the official record.")
        except BudgetExceeded as exc:
            self.cut_short = True
            return await self._conclude(f"Budget ran short ({exc}).")
        if self.max_searches == 0 or self.ctx.meter.searches_left() == 0:
            self.cut_short = True
            return await self._conclude("No search budget left.")
        budget_ran_short = False
        try:
            pending = deque(await self._plan_queries())
            follow: str | None = None
            query = ""
            tried: set[str] = set()
            for iteration in range(1, self.max_iterations + 1):
                self.iteration = iteration
                if follow is not None:
                    source = await self._read(follow, query="", title=follow, snippet="")
                    batch = [source] if source is not None else []
                    follow = None
                elif pending:
                    query = pending.popleft()
                    tried.add(query.casefold())
                    batch = await self._search_and_read(query)
                else:
                    reason = "No further queries to try."
                    break
                if not batch:
                    continue
                assessment = await self._assess(batch, query)
                if self._settled():
                    reason = "Settled by the evidence."
                    break
                if assessment.next_step is NextStep.STOP:
                    reason = "Research stopped: no better sources expected."
                    break
                if (
                    assessment.next_step is NextStep.FOLLOW
                    and assessment.follow_url
                    and is_http_url(assessment.follow_url)
                    and assessment.follow_url not in self.sources
                ):
                    follow = assessment.follow_url
                elif assessment.next_query and assessment.next_query.strip():
                    pending.appendleft(" ".join(assessment.next_query.split()))
                while pending and pending[0].casefold() in tried:
                    pending.popleft()
        except BudgetExceeded as exc:
            reason = f"Budget ran short ({exc})."
            budget_ran_short = self.cut_short = True
        if not budget_ran_short and self._worth_a_second_attempt() and await self._second_attempt():
            reason = (
                "Settled by the evidence after a second search."
                if self._settled()
                else "Still unsettled after a second search."
            )
        return await self._conclude(reason)

    async def recheck(self, prior: list[Evidence], counter: list[Evidence]) -> ClaimOutcome:
        """Re-judge the claim once, given the devil's advocate's counter-evidence.

        Counter-evidence pages are fetched so excerpts are re-validated; if a
        page cannot be fetched, its excerpt is used but it cannot count as a
        primary source. No new searches are made.
        """
        batch: list[Source] = []
        try:
            for ev in counter[:MAX_COUNTER_EVIDENCE]:
                if ev.url in self.sources:
                    continue
                source: Source | None = None
                if is_http_url(ev.url):
                    source = await self._read(
                        ev.url,
                        query=ev.excerpt,
                        title=ev.title,
                        snippet=ev.excerpt,
                        kind="counter-evidence",
                    )
                elif ev.excerpt:
                    source = Source(
                        url=ev.url,
                        title=ev.title,
                        text=ev.excerpt,
                        passages=[ev.excerpt],
                        kind="counter-evidence",
                        can_be_primary=False,
                        suspicious=looks_like_injection(ev.excerpt),
                    )
                    self.sources[ev.url] = source
                    source = None if source.suspicious else source
                if source is not None:
                    batch.append(source)
            for ev in prior:
                if ev.url in self.sources or not ev.excerpt:
                    continue
                source = Source(
                    url=ev.url,
                    title=ev.title,
                    text=ev.excerpt,
                    passages=[ev.excerpt],
                    kind="prior-evidence",
                    can_be_primary=ev.is_primary,
                    retrieved_at=ev.retrieved_at,
                )
                self.sources[ev.url] = source
                batch.append(source)
            if not batch:
                self._step(ResearchAction.STOP, "re-check", "No usable counter-evidence.")
                return self.outcome
            self.actions += 1
            await self._assess(batch, "re-check")
        except BudgetExceeded as exc:
            self._step(ResearchAction.STOP, "re-check", f"Re-check skipped: {exc}.")
            return self.outcome
        return await self._conclude("Re-checked against the devil's advocate's evidence.")

    async def second_look(self, pool: list[Source]) -> ClaimOutcome:
        """Re-judge an unsettled claim against pages fetched for other claims.

        Claims in one document usually share a subject, so a page retrieved for
        one claim often settles its neighbours. Costs no searches or fetches:
        one assessment call, then the verdict rules run again. If nothing in
        the pool is relevant, or the budget is spent, the outcome is unchanged.
        """
        claim_text = self.claim.checkable_text
        scored: list[tuple[int, Source, list[str]]] = []
        for candidate in pool:
            if candidate.url in self.sources or candidate.suspicious or not candidate.text:
                continue
            passages = find_in_page(candidate.text, claim_text)
            score = shared_terms(claim_text, " ".join(passages))
            if passages and score >= SECOND_LOOK_MIN_TERMS:
                scored.append((score, candidate, passages))
        if not scored:
            return self.outcome
        scored.sort(key=lambda item: (-item[0], not is_reputable(item[1].url), item[1].url))
        batch: list[Source] = []
        for _score, candidate, passages in scored[:SECOND_LOOK_SOURCES]:
            source = Source(
                url=candidate.url,
                title=candidate.title,
                text=candidate.text,
                passages=passages,
                kind=candidate.kind,
                can_be_primary=candidate.can_be_primary,
                retrieved_at=candidate.retrieved_at,
            )
            self.sources[source.url] = source
            batch.append(source)
        self.max_tokens += SECOND_LOOK_TOKENS
        self._step(
            ResearchAction.FIND_IN_PAGE,
            "pages gathered for other claims",
            f"{len(batch)} page(s) already fetched in this review look relevant.",
            [source.url for source in batch],
        )
        try:
            await self._assess(batch, "")
        except BudgetExceeded:
            return self.outcome
        if not any(source.evidence is not None for source in batch):
            return self.outcome
        self.outcome.updates = [u for u in self.outcome.updates if not isinstance(u, SetVerdict)]
        self.outcome.findings.clear()
        return await self._conclude("Checked against sources gathered for other claims.")

    # -- verdict -----------------------------------------------------------

    async def _check_support(self, supporting: list[Source], contradicting: list[Source]) -> int:
        """Drop sources whose excerpt does not itself back its stance; return how many.

        Runs after the judgment and before the evidence rules, so a verdict can
        only rest on excerpts that state the fact (or its contradiction). If the
        check cannot run (budget, provider error, bad reply) nothing is dropped;
        a source the reply does not mention is kept.
        """
        sup = [s.evidence for s in supporting if s.evidence is not None]
        con = [s.evidence for s in contradicting if s.evidence is not None]
        try:
            reply = await self._llm(
                prompts.support_messages(self.claim, sup, con, self.context),
                SupportCheck,
                prompts.TAG_SUPPORT,
                200 + _OUT_SUPPORT_PER_SOURCE * (len(sup) + len(con)),
            )
        except SecondReadError:
            return 0
        failed = {c.url for c in reply.checks if not c.backs}
        dropped = 0
        for source in [*supporting, *contradicting]:
            if source.url in failed:
                source.stance = Stance.IRRELEVANT
                source.evidence = None
                dropped += 1
        if dropped:
            self._step(
                ResearchAction.ASSESS,
                "citation check",
                f"{dropped} source(s) dropped: the excerpt does not itself state the fact.",
                [s.url for s in [*supporting, *contradicting] if s.evidence is not None],
            )
        return dropped

    def _backed_correction(self, judgment: Judgment | None, cited: list[Evidence]) -> str | None:
        """The judge's correction, if a cited excerpt states its new details."""
        if judgment is None or not judgment.correction:
            return None
        known = " ".join((self.claim.text, self.claim.standalone or "", self.context))
        if correction_backed(judgment.correction, known, cited):
            return judgment.correction
        self._step(
            ResearchAction.ASSESS,
            "correction check",
            "Suggested correction dropped: no cited excerpt states it.",
            [e.url for e in cited],
        )
        return None

    async def _conclude(self, reason: str) -> ClaimOutcome:
        sources = list(self.sources.values())
        supporting = relevant(sources, Stance.SUPPORTS)
        contradicting = relevant(sources, Stance.CONTRADICTS)
        if self.actions == 0:
            self._step(ResearchAction.STOP, "unchecked", reason)
            return self._finish(Verdict.UNCHECKED, [], None, f"Not checked. {reason}", None)

        judgment: Judgment | None = None
        if supporting or contradicting:
            try:
                judgment = await self._llm(
                    prompts.judge_messages(
                        self.claim,
                        [s.evidence for s in supporting if s.evidence],
                        [s.evidence for s in contradicting if s.evidence],
                        self.context,
                        self.open_parts,
                    ),
                    Judgment,
                    prompts.TAG_JUDGE,
                    _OUT_JUDGE,
                    # Research may have spent the claim's allowance. The verdict
                    # still needs its judge: skipping it gave verdicts with no
                    # part-by-part check and every source cited.
                    reserved=True,
                )
            except BudgetExceeded:
                judgment = None
                self.cut_short = True
            except ProviderError as exc:  # decide from the evidence alone
                judgment = None
                self.outcome.error = f"judge failed: {type(exc).__name__}"

        if (
            self.check_support
            and (supporting or contradicting)
            and await self._check_support(supporting, contradicting)
        ):
            sources = list(self.sources.values())
            supporting = relevant(sources, Stance.SUPPORTS)
            contradicting = relevant(sources, Stance.CONTRADICTS)

        sup_settled = settles(sources, Stance.SUPPORTS)
        con_settled = settles(sources, Stance.CONTRADICTS)
        contested = True
        stale = False
        if judgment is not None:
            proposed, confidence = judgment.verdict, judgment.confidence
            explanation = judgment.explanation
            contested = judgment.contested
            # For a numeric dispute, code decides whether anything backs the
            # claim's own value: sources that confirm the date or the score
            # do not contest a disputed count.
            by_numbers = contested_numbers(
                self.claim.checkable_text,
                [s.evidence for s in supporting if s.evidence is not None],
                [s.evidence for s in contradicting if s.evidence is not None],
            )
            if by_numbers is not None:
                contested = by_numbers
            if proposed == "wrong" and judgment.time_sensitive:
                # A figure that changes over time, contradicted by evidence
                # that may be older than the draft: an earlier value, not an
                # error. Reported as could-not-verify.
                proposed, stale = "unsupported", True
                explanation = (
                    "This figure changes over time, and the sources that disagree with it "
                    f"may be older than the draft. {explanation}"
                ).strip()
            # A claim is verified only if every checkable part is. Enforced
            # here, so one confirmed part cannot carry the whole sentence.
            failing = [p for p in judgment.parts if p.verdict != "verified"]
            if proposed == "verified" and failing:
                proposed = "wrong" if any(p.verdict == "wrong" for p in failing) else "unsupported"
                listed = "; ".join(_clip(p.part, 80) for p in failing[:4])
                explanation = f"Not confirmed: {listed}. {explanation}".strip()
        elif sup_settled != con_settled:
            proposed = "verified" if sup_settled else "wrong"
            decisive = supporting if sup_settled else contradicting
            primary = any(s.evidence and s.evidence.is_primary for s in decisive)
            confidence = 0.8 if primary else 0.65
            explanation = "Decided from the evidence without a final judgment call."
        else:
            proposed, confidence, explanation = "unsupported", 0.3, ""

        missing = self._missing_note()
        if missing and proposed == "wrong":
            explanation = f"{missing} {explanation}".strip()

        shows = {c.url: c.shows for c in judgment.citations if c.shows.strip()} if judgment else {}

        def evidence_of(items: list[Source], *, needed: bool = True) -> list[Evidence]:
            # Cite only what the judge relied on: it read each excerpt, so a
            # source whose excerpt does not back the verdict is dropped. The
            # verdict rules above still see every source, so this never loosens
            # them. ``needed``: the verdict rests on these sources, so if the
            # judge named none of them, all are kept rather than citing nothing.
            found = [s for s in items if s.evidence is not None]
            cited = [s for s in found if s.url in shows]
            if not cited and (judgment is None or needed):
                cited = found
            return [self._cite(s, shows.get(s.url, "")) for s in cited]

        if proposed == "verified" and sup_settled:
            self._step(ResearchAction.STOP, "verified", reason, [s.url for s in supporting])
            return self._finish(
                Verdict.VERIFIED, evidence_of(supporting), confidence, explanation, None
            )
        if (
            proposed == "verified"
            and judgment is not None
            and confidence >= SINGLE_SOURCE_MIN_CONFIDENCE
            and reputably_supported(sources)
        ):
            # Relaxed rule for uncontested facts: one reputable source is
            # enough when nothing retrieved contradicts the claim.
            note = "Supported by one reputable source; nothing retrieved contradicts it."
            self._step(ResearchAction.STOP, "verified", note, [s.url for s in supporting])
            return self._finish(
                Verdict.VERIFIED,
                evidence_of(supporting),
                min(confidence, SINGLE_SOURCE_MAX_CONFIDENCE),
                f"{note} {explanation}".strip(),
                None,
            )
        if proposed == "wrong" and con_settled:
            self._step(ResearchAction.STOP, "wrong", reason, [s.url for s in contradicting])
            cited = evidence_of(contradicting)
            correction = self._backed_correction(judgment, cited)
            return self._finish(Verdict.WRONG, cited, confidence, explanation, correction)
        if (
            proposed == "wrong"
            and judgment is not None
            and not contested
            and confidence >= SINGLE_SOURCE_MIN_CONFIDENCE
            and reputably_contradicted(sources)
        ):
            # Mirror of the single-source rule for "verified": one reputable
            # source contradicts the claim and nothing retrieved supports the
            # disputed detail.
            note = (
                "One reputable source contradicts this, and nothing retrieved supports "
                "the disputed detail."
            )
            self._step(ResearchAction.STOP, "wrong", note, [s.url for s in contradicting])
            cited = evidence_of(contradicting)
            return self._finish(
                Verdict.WRONG,
                cited,
                min(confidence, SINGLE_SOURCE_MAX_CONFIDENCE),
                f"{note} {explanation}".strip(),
                self._backed_correction(judgment, cited),
            )

        # Not settled. Either the sources we found do not back the claim as
        # written (a finding the author should act on), or we simply could not
        # confirm it (a lower-severity note: absence of evidence is not error).
        could_not_confirm = stale
        unsourced = False
        if stale:
            note = explanation
        elif proposed == "wrong":
            note = (
                "One source contradicts this claim; a second independent source would settle it. "
                f"{explanation}"
            )
        elif proposed == "verified":
            could_not_confirm = True
            note = (
                "Only weak sourcing was found: not a primary source, a reputable outlet or "
                f"two independent sources. {explanation}"
            )
        elif contradicting and explanation:
            note = explanation
        elif supporting and explanation:
            # Sources back part of the claim and dispute none of it: the rest
            # could not be confirmed, which is not a must-fix.
            could_not_confirm = True
            note = explanation
        else:
            could_not_confirm = True
            note = "No relevant source was found within the research budget."
            # Only when pages were really read: a failed search says nothing.
            unsourced = any(s.passages for s in sources) and needs_a_source(
                self.claim.checkable_text, self.context
            )
        if missing and proposed != "wrong":
            # The registry has no record of an ID the claim names: something for
            # the author to fix, not a could-not-verify note.
            could_not_confirm = unsourced = False
            note = f"{missing} {note}"
        confidence = min(confidence, 0.5)
        self._step(ResearchAction.STOP, "unsupported", f"{reason} {note}")
        # Only the side the judge leaned to is kept when it named no source there;
        # sources it turned down on the other side must not come back as citations.
        leaning = judgment.verdict if judgment is not None else ""
        evidence = evidence_of(supporting, needed=leaning == "verified")
        evidence += evidence_of(contradicting, needed=leaning == "wrong")
        evidence.sort(key=lambda e: not e.is_primary)
        return self._finish(
            Verdict.UNSUPPORTED,
            evidence,
            confidence,
            note.strip(),
            None,
            could_not_confirm=could_not_confirm,
            unsourced=unsourced,
        )

    def _cite(self, source: Source, shows: str) -> Evidence:
        """The source's evidence as the report cites it: readable, and labelled."""
        assert source.evidence is not None
        evidence = source.evidence.model_copy(
            update={
                "excerpt": with_context(
                    source.evidence.excerpt, source.text, self.claim.checkable_text
                )
            }
        )
        return evidence.model_copy(update={"shows": checked_shows(shows, evidence)})

    def fail(self, exc: BaseException) -> ClaimOutcome:
        """Degrade after a provider failure: keep the trail, mark the claim unchecked."""
        self.outcome.findings.clear()
        self.outcome.updates = [u for u in self.outcome.updates if not isinstance(u, SetVerdict)]
        self._step(ResearchAction.STOP, "error", f"Provider error ({type(exc).__name__}).")
        outcome = self._finish(
            Verdict.UNCHECKED, [], None, "Not checked: a provider error stopped the research.", None
        )
        message = " ".join(str(exc).split())[:200]
        outcome.error = f"{type(exc).__name__}: {message}" if message else type(exc).__name__
        return outcome

    def _finish(
        self,
        verdict: Verdict,
        evidence: list[Evidence],
        confidence: float | None,
        note: str,
        correction: str | None,
        *,
        could_not_confirm: bool = False,
        unsourced: bool = False,
    ) -> ClaimOutcome:
        note = _clip(note)
        self.outcome.updates.append(
            SetVerdict(
                claim_id=self.claim.id,
                verdict=verdict,
                evidence=evidence,
                confidence=confidence,
                note=note,
            )
        )
        if verdict is Verdict.WRONG:
            self.outcome.findings.append(
                Finding(
                    agent=AgentName.FACTCHECK,
                    severity=Severity.FACTUAL_ERROR,
                    span=self.claim.span,
                    message=_clip(f"Retrieved evidence contradicts this claim. {note}"),
                    evidence=evidence,
                    suggestion=_clip(correction) if correction else NO_CORRECTION,
                    claim_ids=[self.claim.id],
                )
            )
        elif verdict is Verdict.UNSUPPORTED and unsourced:
            # A share, ratio or multiple that no source states and the draft
            # does not source: the author has to fix it even though nothing
            # contradicts it.
            self.outcome.findings.append(
                Finding(
                    agent=AgentName.FACTCHECK,
                    severity=Severity.UNSUPPORTED,
                    span=self.claim.span,
                    message=(
                        "This statistic has no source: the search found none that states it, "
                        "and the draft does not link to one."
                    ),
                    evidence=evidence,
                    suggestion="Add the source for this figure, or cut or soften it.",
                    claim_ids=[self.claim.id],
                )
            )
        elif verdict is Verdict.UNSUPPORTED and could_not_confirm:
            # Lower severity: we could not confirm it, which is not the same as
            # the claim being unsupported. Reported under "Could not verify".
            self.outcome.findings.append(
                Finding(
                    agent=AgentName.FACTCHECK,
                    severity=Severity.CONSIDER,
                    span=self.claim.span,
                    message=_clip(f"Could not confirm this claim from retrieved sources. {note}"),
                    evidence=evidence,
                    suggestion="Double-check this detail, and add a source if you have one.",
                    claim_ids=[self.claim.id],
                )
            )
        elif verdict is Verdict.UNSUPPORTED:
            self.outcome.findings.append(
                Finding(
                    agent=AgentName.FACTCHECK,
                    severity=Severity.UNSUPPORTED,
                    span=self.claim.span,
                    message=_clip(f"Retrieved sources do not back this claim as written. {note}"),
                    evidence=evidence,
                    suggestion="Check this against the sources, then correct or soften it.",
                    claim_ids=[self.claim.id],
                )
            )
        self.outcome.verdict = verdict
        self.outcome.could_not_confirm = verdict is Verdict.UNSUPPORTED and could_not_confirm
        self.outcome.usage = self.usage
        return self.outcome
