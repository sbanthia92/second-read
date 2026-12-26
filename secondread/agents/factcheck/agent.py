"""The fact-checker agent: ``Agent``, ``Rechecker`` and ``Debater``.

For each factual claim in the ledger (most important first, at most
``max_claims``), it runs a bounded research loop (see ``research.py``) and
returns ``SetVerdict`` and ``AddResearchStep`` ledger updates plus findings
for wrong (``Severity.FACTUAL_ERROR``) and unsupported
(``Severity.UNSUPPORTED``) claims. It never mutates the ledger.

Deep research (the full 3-iteration loop) goes to the plan's
``deep_research_claim_ids``, or to the top ``default_deep_claims`` claims
when there is no plan. Other claims get a single search. Claims beyond the
cap, or that find the budget exhausted, are marked ``unchecked``. Provider
failures degrade the affected claims to ``unchecked`` and set
``AgentResult.error``, as does a run where most page fetches failed; the job
never fails because of the fact-checker.

With a ``VerdictCache`` (the review cache, issue #13), a claim that did not
change reuses its stored verdict and skips research entirely. The key covers
the claim, its context, the model, the prompt version and the profile. What
counts as a change depends on the verdict (see ``lookup_keys``):

- **Verified:** the claim's own sentence, plus the sentences before it in the
  paragraph if it leans on them ("They won it"). Editing another sentence does
  not buy a second check of a fact that already held.
- **Wrong, unsupported, could not verify:** anything in the paragraph. The
  author may have fixed the problem next to the claim (a source link, a
  qualifier), so any edit there checks it again.

Unchecked claims, errors, and "could not verify" from research that was cut
short or mostly could not read its pages are never stored.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import re
from collections import Counter
from pathlib import Path

from secondread.agents.extractor.reuse import is_contextual, segment
from secondread.agents.factcheck import prompts
from secondread.agents.factcheck.research import (
    ClaimOutcome,
    ClaimResearch,
    estimate_tokens,
    surrounding_context,
)
from secondread.agents.factcheck.schemas import DebateReply, TriageReply
from secondread.agents.factcheck.sources import (
    Source,
    has_checkable_detail,
    is_statistic,
)
from secondread.contracts import (
    REUSED_VERDICT_INPUT,
    AddResearchStep,
    AgentName,
    AgentResult,
    Claim,
    ClaimBudget,
    ClaimType,
    DebatePosition,
    Evidence,
    LedgerUpdate,
    ModelTier,
    ProgressEvent,
    ProgressStep,
    ResearchAction,
    ResearchStep,
    ReviewContext,
    SecondReadError,
    SetVerdict,
    Usage,
    Verdict,
    new_id,
)
from secondread.providers.cache import (
    CachedVerdict,
    DiskCache,
    VerdictCache,
    model_id,
    source_version,
)

DEFAULT_MAX_CLAIMS = 20
DEFAULT_DEEP_CLAIMS = 5
DEFAULT_CONCURRENCY = 3
FETCH_FAILURE_SHARE = 0.5
"""Above this share of failed page fetches, the fact-check is flagged degraded."""
MIN_FETCHES_TO_FLAG = 3
"""Fewer fetch attempts than this are too few to call fetching broken."""
_OUT_DEBATE = 600
_OUT_TRIAGE_PER_CLAIM = 40


def _describe(exc: BaseException) -> str:
    """Short, safe error text (provider messages never contain keys or document text)."""
    message = " ".join(str(exc).split())[:200]
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


_PROMPT_FILES = ("prompts.py", "schemas.py", "research.py", "sources.py", "agent.py")
"""Files whose text defines how a verdict is reached; any edit to them changes
``prompt_version`` and so retires every cached verdict."""


@functools.cache
def prompt_version() -> str:
    """A hash of the fact-check prompts and verdict rules (``_PROMPT_FILES``)."""
    here = Path(__file__).parent
    return source_version(here / name for name in _PROMPT_FILES)


_REFERS_BACK = re.compile(
    r"\b(?:it|its|they|them|their|theirs|he|him|his|she|her|hers|this|that|these|those|"
    r"former|latter|same|such|there|then)\b",
    re.IGNORECASE,
)


def own_context(text: str, claim: Claim) -> str:
    """The part of ``text`` that gives ``claim`` its meaning: its own sentence,
    and, if it leans on them, the title and the sentences before it in its
    paragraph.

    It leans on them if its standalone form names something its sentence does
    not, or if it holds a word that may refer back. Such a word often does not
    ("said that"); treating it as if it did only costs a fresh check.
    """
    home = [s for s in segment(text) if s.span.overlaps(claim.span)]
    if not home:
        return surrounding_context(text, claim.span.start, claim.span.end)
    start, end = home[0].span.start, home[-1].span.end
    own = text[start:end]
    if not (is_contextual(claim.standalone, own) or _REFERS_BACK.search(own)):
        return " ".join(own.split())
    title = " ".join(text.strip().split("\n", 1)[0].split())
    return f"{title}\n{' '.join(text[home[0].paragraph.start : end].split())}"


def verdict_key(
    ctx: ReviewContext,
    claim: Claim,
    *,
    deep: bool | None,
    check_support: bool,
    context: str | None = None,
) -> str:
    """The verdict cache key for ``claim`` in this review.

    ``deep`` is the research depth, or None for a verdict that holds at any
    depth. ``context`` defaults to the claim's paragraph and the title.
    """
    if context is None:
        context = surrounding_context(ctx.document.text, claim.span.start, claim.span.end)
    return DiskCache.key_of(
        "verdict",
        claim.text,
        claim.standalone,
        context,
        model_id(ctx.llm, ModelTier.MID, (prompts.TAG_ASSESS, prompts.TAG_JUDGE)),
        prompt_version(),
        ctx.profile.value,
        deep,
        check_support,
    )


def _own_key(ctx: ReviewContext, claim: Claim, *, check_support: bool) -> str:
    context = "own\n" + own_context(ctx.document.text, claim)
    return verdict_key(ctx, claim, deep=None, check_support=check_support, context=context)


def lookup_keys(ctx: ReviewContext, claim: Claim, *, deep: bool, check_support: bool) -> list[str]:
    """Every key a usable verdict for ``claim`` may be stored under.

    A verified or wrong verdict met the evidence rules, so the depth it took
    does not matter. An open one counts only if its research was at least as
    deep as this review's plan asks for.
    """
    key = functools.partial(verdict_key, ctx, claim, check_support=check_support)
    keys = [key(deep=None), key(deep=True)]
    if not deep:
        keys.append(key(deep=False))
    return [*keys, _own_key(ctx, claim, check_support=check_support)]


def storage_keys(
    ctx: ReviewContext, claim: Claim, verdict: Verdict, *, deep: bool, check_support: bool
) -> list[str]:
    """The keys to store ``verdict`` under (see ``lookup_keys``)."""
    settled = verdict in (Verdict.VERIFIED, Verdict.WRONG)
    keys = [verdict_key(ctx, claim, deep=None if settled else deep, check_support=check_support)]
    if verdict is Verdict.VERIFIED:
        keys.append(_own_key(ctx, claim, check_support=check_support))
    return keys


def _replay(claim: Claim, cached: CachedVerdict) -> ClaimOutcome:
    """Re-attach a cached verdict, its research trail and findings to ``claim``."""
    outcome = ClaimOutcome(claim_id=claim.id, verdict=cached.verdict)
    outcome.updates.extend(AddResearchStep(claim_id=claim.id, step=step) for step in cached.steps)
    outcome.updates.append(
        AddResearchStep(
            claim_id=claim.id,
            step=ResearchStep(
                agent=AgentName.FACTCHECK,
                iteration=1,
                action=ResearchAction.STOP,
                input=REUSED_VERDICT_INPUT,
                summary="Reused the verdict from a review of the same claim on "
                f"{cached.saved_at:%Y-%m-%d %H:%M} UTC.",
            ),
        )
    )
    outcome.updates.append(
        SetVerdict(
            claim_id=claim.id,
            verdict=cached.verdict,
            evidence=cached.evidence,
            confidence=cached.confidence,
            note=cached.note,
        )
    )
    outcome.findings.extend(
        f.model_copy(update={"id": new_id("find"), "span": claim.span, "claim_ids": [claim.id]})
        for f in cached.findings
    )
    return outcome


def _storable(research: ClaimResearch) -> CachedVerdict | None:
    """The research's outcome as a cache entry, or None if it must not be reused."""
    outcome, claim = research.outcome, research.claim
    if outcome.error:
        return None
    if outcome.could_not_confirm and (
        research.cut_short or len(research.fetch_failures) > research.fetches * FETCH_FAILURE_SHARE
    ):
        return None  # it may be confirmed next time: more budget, pages that load
    if outcome.verdict not in (Verdict.VERIFIED, Verdict.WRONG, Verdict.UNSUPPORTED):
        return None
    verdicts = [u for u in outcome.updates if isinstance(u, SetVerdict)]
    if not verdicts:
        return None
    final = verdicts[-1]
    return CachedVerdict(
        claim=claim.text,
        verdict=final.verdict,
        evidence=final.evidence,
        confidence=final.confidence,
        note=final.note,
        findings=outcome.findings,
        steps=[u.step for u in outcome.updates if isinstance(u, AddResearchStep)],
    )


def _fetch_problem(researches: list[ClaimResearch]) -> str:
    """A notice when most page fetches failed, or empty.

    Failed fetches fall back to search snippets, which rarely hold the detail
    a claim hinges on and never count as primary sources. When most fetches
    fail, verdicts rest on snippets alone and "could not verify" mostly means
    "could not read", so the review must say so instead of looking clean.
    """
    attempts = sum(r.fetches for r in researches)
    reasons = [reason for r in researches for reason in r.fetch_failures]
    if attempts < MIN_FETCHES_TO_FLAG or len(reasons) <= attempts * FETCH_FAILURE_SHARE:
        return ""
    common, _ = Counter(reasons).most_common(1)[0]
    return (
        f"{len(reasons)} of {attempts} page fetches failed (mostly: {common}), so verdicts "
        "rest on search snippets only"
    )


class FactCheckAgent:
    """Verifies factual claims against retrieved sources."""

    def __init__(
        self,
        *,
        max_claims: int = DEFAULT_MAX_CLAIMS,
        default_deep_claims: int = DEFAULT_DEEP_CLAIMS,
        concurrency: int = DEFAULT_CONCURRENCY,
        memory_first: bool = False,
        check_citations: bool = False,
        verdict_cache: VerdictCache | None = None,
    ) -> None:
        self.verdict_cache = verdict_cache
        self.max_claims = max_claims
        self.default_deep_claims = default_deep_claims
        self.concurrency = max(1, concurrency)
        self.memory_first = memory_first
        self.check_citations = check_citations

    @property
    def name(self) -> str:
        """``AgentName.FACTCHECK``."""
        return AgentName.FACTCHECK.value

    # -- Agent -------------------------------------------------------------

    async def run(self, ctx: ReviewContext) -> AgentResult:
        """Fact-check the ledger's factual claims. Never raises."""
        try:
            return await self._run(ctx)
        except Exception as exc:  # last-resort degradation; the job must go on
            return AgentResult(agent=self.name, error=f"fact-check unavailable ({_describe(exc)})")

    async def _run(self, ctx: ReviewContext) -> AgentResult:
        # Factual claims first, then argumentative claims that still state
        # checkable details (a year, a score, a statistic): an argument built
        # on a wrong fact is still a wrong fact.
        claims = ctx.ledger.claims(ClaimType.FACTUAL) + [
            c
            for c in ctx.ledger.claims(ClaimType.THESIS, ClaimType.SUPPORTING)
            if has_checkable_detail(c.text)
        ]
        if not claims:
            return AgentResult(agent=self.name)
        plan = ctx.plan
        if plan is not None:
            deep_ids = set(plan.deep_research_claim_ids)
        else:
            deep_ids = {c.id for c in claims[: min(self.default_deep_claims, self.max_claims)]}
        # Statistics first, so an invented figure in a long draft is not the one
        # left out by the cap. The order is otherwise unchanged.
        claims.sort(key=lambda c: not is_statistic(c.checkable_text))
        selected: list[Claim] = []
        skipped: list[Claim] = []
        for index, claim in enumerate(claims):
            (selected if index < self.max_claims or claim.id in deep_ids else skipped).append(claim)
        # Review cache: a stored verdict for an unchanged claim skips research
        # (and triage) for that claim.
        reused: dict[str, ClaimOutcome] = {}
        if self.verdict_cache is not None:
            for claim in selected:
                for key in lookup_keys(
                    ctx, claim, deep=claim.id in deep_ids, check_support=self.check_citations
                ):
                    cached = self.verdict_cache.get(key)
                    if cached is not None:
                        reused[claim.id] = _replay(claim, cached)
                        break
            if reused:
                ctx.emit_progress(
                    ProgressEvent(
                        step=ProgressStep.REVIEWING,
                        message=f"Reusing {len(reused)} cached fact-check verdict(s)",
                        percent=0.0,
                    )
                )
        to_check = [c for c in selected if c.id not in reused]
        triage_usage = Usage()
        if self.memory_first and deep_ids:
            settled, triage_usage = await self._triage(
                ctx, [c for c in to_check if c.id in deep_ids]
            )
            deep_ids -= settled

        semaphore = asyncio.Semaphore(self.concurrency)
        started = 0
        researches: list[ClaimResearch] = []

        async def check(claim: Claim) -> ClaimOutcome:
            nonlocal started
            async with semaphore:
                started += 1
                ctx.emit_progress(
                    ProgressEvent(
                        step=ProgressStep.REVIEWING,
                        message=f"Fact-checking claim {started} of {len(to_check)}",
                        percent=100.0 * (started - 1) / len(to_check),
                    )
                )
                budget = plan.budget_for(claim.id) if plan is not None else ClaimBudget()
                research = ClaimResearch(
                    ctx,
                    claim,
                    budget,
                    deep=claim.id in deep_ids,
                    check_support=self.check_citations,
                )
                researches.append(research)
                try:
                    return await research.run()
                except SecondReadError as exc:
                    return research.fail(exc)

        checked = iter(await asyncio.gather(*(check(c) for c in to_check)))
        outcomes = [reused[c.id] if c.id in reused else next(checked) for c in selected]

        # Second look: claims in one document share a subject, so pages fetched
        # for one claim often settle another. No new searches or fetches.
        pool: dict[str, Source] = {}
        for research in researches:
            for source in research.sources.values():
                if source.kind == "page" and source.text and not source.suspicious:
                    pool.setdefault(source.url, source)

        async def revisit(research: ClaimResearch) -> None:
            async with semaphore:
                # A failed second look keeps the first verdict.
                with contextlib.suppress(SecondReadError):
                    await research.second_look(list(pool.values()))
                research.outcome.usage = research.usage

        unsettled = [r for r in researches if r.outcome.verdict is Verdict.UNSUPPORTED]
        if pool and unsettled:
            ctx.emit_progress(
                ProgressEvent(
                    step=ProgressStep.REVIEWING,
                    message=f"Re-reading gathered sources for {len(unsettled)} unsettled claim(s)",
                    percent=95.0,
                )
            )
            await asyncio.gather(*(revisit(r) for r in unsettled))

        if self.verdict_cache is not None:
            for research in researches:
                entry = _storable(research)
                if entry is None:
                    continue
                for key in storage_keys(
                    ctx,
                    research.claim,
                    entry.verdict,
                    deep=research.deep,
                    check_support=self.check_citations,
                ):
                    self.verdict_cache.put(key, entry)

        updates: list[LedgerUpdate] = []
        findings = []
        usage = triage_usage
        errors: list[str] = []
        for outcome in outcomes:
            updates.extend(outcome.updates)
            findings.extend(outcome.findings)
            usage = usage + outcome.usage
            if outcome.error:
                errors.append(outcome.error)
        for claim in skipped:
            updates.append(
                SetVerdict(
                    claim_id=claim.id,
                    verdict=Verdict.UNCHECKED,
                    note=f"Not checked: only the top {self.max_claims} factual claims are checked.",
                )
            )
        # The fetch notice goes first: report notes are clipped, and it is
        # the one that explains a wall of "could not verify".
        problems = [p for p in [_fetch_problem(researches)] if p]
        if errors:
            problems.append(
                f"{len(errors)} of {len(selected)} claim(s) could not be fully checked "
                f"({errors[0]})"
            )
        error = f"fact-check degraded: {'; '.join(problems)}" if problems else None
        return AgentResult(
            agent=self.name, findings=findings, ledger_updates=updates, usage=usage, error=error
        )

    async def _triage(self, ctx: ReviewContext, claims: list[Claim]) -> tuple[set[str], Usage]:
        """IDs of claims the model is confident are well-known true facts.

        Those lose deep research (they still get one round). Any failure, or an
        unknown ID in the reply, demotes nothing.
        """
        if not claims:
            return set(), Usage()
        messages = prompts.triage_messages(claims)
        max_tokens = 200 + _OUT_TRIAGE_PER_CLAIM * len(claims)
        try:
            ctx.meter.require_tokens(estimate_tokens(messages, max_tokens))
            response = await ctx.llm.complete(
                messages,
                schema=TriageReply,
                model_tier=ModelTier.MID,
                tag=prompts.TAG_TRIAGE,
                max_tokens=max_tokens,
            )
        except SecondReadError:
            return set(), Usage()
        ctx.meter.charge(response.usage)
        reply = response.parsed
        if not isinstance(reply, TriageReply):
            return set(), response.usage
        known = {c.id for c in claims}
        return {i.claim_id for i in reply.claims if i.settled and i.claim_id in known}, (
            response.usage
        )

    # -- Rechecker ---------------------------------------------------------

    async def recheck(
        self, ctx: ReviewContext, claim_id: str, counter_evidence: list[Evidence]
    ) -> AgentResult:
        """Re-judge one claim against counter-evidence. Never raises."""
        try:
            entry = ctx.ledger.get(claim_id)
        except KeyError:
            return AgentResult(agent=self.name, error=f"re-check: unknown claim {claim_id!r}")
        budget = ctx.plan.budget_for(claim_id) if ctx.plan is not None else ClaimBudget()
        research = ClaimResearch(
            ctx, entry.claim, budget, deep=True, check_support=self.check_citations
        )
        try:
            outcome = await research.recheck(entry.verdict_evidence, counter_evidence)
        except SecondReadError as exc:
            # Keep the original verdict: a failed re-check changes nothing.
            return AgentResult(
                agent=self.name,
                ledger_updates=list(research.outcome.updates),
                usage=research.usage,
                error=f"re-check failed ({_describe(exc)})",
            )
        except Exception as exc:
            return AgentResult(agent=self.name, error=f"re-check failed ({_describe(exc)})")
        return AgentResult(
            agent=self.name,
            findings=outcome.findings,
            ledger_updates=outcome.updates,
            usage=outcome.usage,
            error=outcome.error,
        )

    # -- Debater -----------------------------------------------------------

    async def respond(
        self, ctx: ReviewContext, claim_id: str, opposing_evidence: list[Evidence]
    ) -> DebatePosition:
        """Answer the devil's advocate's evidence once. Never raises."""
        try:
            entry = ctx.ledger.get(claim_id)
        except KeyError:
            return DebatePosition(
                agent=self.name, claim_id=claim_id, argument="Unknown claim; no position."
            )
        ours = list(entry.verdict_evidence)
        fallback = DebatePosition(
            agent=self.name,
            claim_id=claim_id,
            argument=f"The fact-checker could not respond; its verdict ({entry.verdict}) "
            "stands on the evidence it cited.",
            evidence=ours,
        )
        messages = prompts.debate_messages(
            entry.claim, entry.verdict.value, entry.verdict_note, ours, list(opposing_evidence)
        )
        try:
            ctx.meter.require_tokens(estimate_tokens(messages, _OUT_DEBATE))
            response = await ctx.llm.complete(
                messages,
                schema=DebateReply,
                model_tier=ModelTier.MID,
                tag=prompts.TAG_DEBATE,
                max_tokens=_OUT_DEBATE,
            )
        except SecondReadError:
            return fallback
        ctx.meter.charge(response.usage)
        reply = response.parsed
        if not isinstance(reply, DebateReply):
            return fallback
        cited = [e for e in ours if e.url in set(reply.evidence_urls)] or ours
        argument = " ".join(reply.argument.split())[:1000] or fallback.argument
        return DebatePosition(
            agent=self.name,
            claim_id=claim_id,
            argument=argument,
            evidence=cited,
            concedes=reply.concedes,
        )
