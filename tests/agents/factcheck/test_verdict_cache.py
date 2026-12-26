"""The review cache in the fact-checker: reused verdicts and free cached searches (#13)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from secondread.agents.factcheck import FactCheckAgent
from secondread.agents.factcheck.agent import own_context, prompt_version, verdict_key
from secondread.contracts import (
    AuthError,
    Budget,
    BudgetMeter,
    ClaimLedger,
    ClaimType,
    Document,
    Profile,
    ResearchAction,
    Severity,
    Verdict,
)
from secondread.contracts.models import utcnow
from secondread.orchestrator.authwatch import AuthWatch, WatchedLLM
from secondread.providers import cache as cache_module
from secondread.providers.cache import CachingSearchClient, VerdictCache
from secondread.testing.fakes import (
    OPINION_DOC,
    FakeFetcher,
    FakeLLM,
    FakeSearch,
    claim_for,
    make_context,
)
from tests.agents.factcheck.test_agent import (
    GEN_TEXT,
    GEN_URL,
    GOALS,
    NEWS_TEXT,
    NEWS_URL,
    NO_NEW_QUERY,
    PL_TEXT,
    PL_URL,
    POINTS,
    STATS_A,
    STATS_A_TEXT,
    STATS_B,
    STATS_B_TEXT,
    _open_claim_llm,
    assert_applies,
    assess,
    hit,
    judge,
    src,
    steps,
    verdicts,
)

QUERY = "Liverpool 2019-20 Premier League points"


def _ledger(doc: Document, quote: str, claim_id: str) -> ClaimLedger:
    ledger = ClaimLedger()
    ledger.add_claim(claim_for(doc, quote, ClaimType.FACTUAL, 0.6, id=claim_id))
    return ledger


def _entries(directory: Path) -> list[Path]:
    return list(directory.glob("*.json"))


def _corrupt(directory: Path) -> None:
    for entry in _entries(directory):
        entry.write_text("{not json", "utf-8")


def _verifying_llm() -> FakeLLM:
    return FakeLLM(
        {
            "factcheck.retry": NO_NEW_QUERY,
            "factcheck.queries": {"queries": [QUERY]},
            "factcheck.assess": assess(
                src(PL_URL, "supports", "Liverpool: played 38, won 32, points 99.", primary=True),
                src(NEWS_URL, "supports", NEWS_TEXT),
            ),
            "factcheck.judge": judge("verified", 0.95, cites=[PL_URL]),
        }
    )


def _points_search() -> FakeSearch:
    return FakeSearch({"liverpool": [hit(NEWS_URL, "News"), hit(PL_URL, "Table", rank=2)]})


def _points_fetcher() -> FakeFetcher:
    return FakeFetcher(dict({PL_URL: PL_TEXT, NEWS_URL: NEWS_TEXT}.items()))


async def _first_review(cache: VerdictCache, doc: Document = OPINION_DOC) -> None:
    ctx = make_context(
        doc,
        ledger=_ledger(doc, POINTS, "c_points"),
        llm=_verifying_llm(),
        search=_points_search(),
        fetcher=_points_fetcher(),
    )
    result = await FactCheckAgent(verdict_cache=cache).run(ctx)
    assert verdicts(result)["c_points"].verdict is Verdict.VERIFIED


async def test_a_cached_verdict_skips_research(tmp_path: Path):
    cache = VerdictCache(tmp_path)
    await _first_review(cache)

    ledger = _ledger(OPINION_DOC, POINTS, "c_again")  # a new review: new claim IDs
    llm, search, fetcher = FakeLLM(), FakeSearch(), FakeFetcher()
    ctx = make_context(ledger=ledger, llm=llm, search=search, fetcher=fetcher)
    result = await FactCheckAgent(verdict_cache=cache).run(ctx)

    verdict = verdicts(result)["c_again"]
    assert verdict.verdict is Verdict.VERIFIED
    assert verdict.confidence == 0.95
    assert [e.url for e in verdict.evidence] == [PL_URL]
    assert verdict.evidence[0].is_primary
    # No model call, search or fetch: research was skipped entirely.
    assert llm.calls == [] and search.queries == [] and fetcher.fetched == []
    assert ctx.meter.used.search_calls == 0
    assert ctx.meter.used.total_tokens == 0
    assert {v.claim for v in cache.stored()} == {POINTS}
    # The research trail is replayed for the new claim and says it was reused.
    trail = steps(result, "c_again")
    assert trail[0].step.action is ResearchAction.SEARCH
    assert "Reused the verdict" in trail[-1].step.summary
    assert result.error is None
    assert_applies(result, ledger)


async def test_a_cached_wrong_verdict_keeps_its_finding_on_the_new_claim(tmp_path: Path):
    cache = VerdictCache(tmp_path)

    def llm() -> FakeLLM:
        return FakeLLM(
            {
                "factcheck.retry": NO_NEW_QUERY,
                "factcheck.queries": {"queries": ["most goals from high press 2019-20"]},
                "factcheck.assess": assess(
                    src(STATS_A, "contradicts", STATS_A_TEXT),
                    src(STATS_B, "contradicts", STATS_B_TEXT),
                ),
                "factcheck.judge": judge("wrong", 0.85, correction="Manchester City led it."),
            }
        )

    first = make_context(
        ledger=_ledger(OPINION_DOC, GOALS, "c_goals"),
        llm=llm(),
        search=FakeSearch({"press": [hit(STATS_A), hit(STATS_B, rank=2)]}),
        fetcher=FakeFetcher(dict({STATS_A: STATS_A_TEXT, STATS_B: STATS_B_TEXT}.items())),
    )
    [original] = (await FactCheckAgent(verdict_cache=cache).run(first)).findings

    ledger = _ledger(OPINION_DOC, GOALS, "c_goals_2")
    second_llm = FakeLLM()
    ctx = make_context(ledger=ledger, llm=second_llm)
    result = await FactCheckAgent(verdict_cache=cache).run(ctx)

    assert second_llm.calls == []
    assert verdicts(result)["c_goals_2"].verdict is Verdict.WRONG
    [finding] = result.findings
    assert finding.severity is Severity.FACTUAL_ERROR
    assert finding.claim_ids == ["c_goals_2"]
    assert finding.span == ledger.get("c_goals_2").claim.span
    assert finding.id != original.id
    assert finding.suggestion == "Manchester City led it."
    assert_applies(result, ledger)


def _open_review(doc: Document, *, fetcher: FakeFetcher | None = None):
    """A context whose research finds nothing on POINTS: "could not verify"."""
    return make_context(
        doc,
        ledger=_ledger(doc, POINTS, "c_points"),
        llm=_open_claim_llm(**{"factcheck.retry": {"queries": ["second query"]}}),
        search=FakeSearch({"first query": [hit(GEN_URL)], "second query": [hit(NEWS_URL)]}),
        fetcher=fetcher or FakeFetcher(dict({GEN_URL: GEN_TEXT, NEWS_URL: NEWS_TEXT}.items())),
    )


def _with_neighbour(sentence: str) -> Document:
    """OPINION_DOC with ``sentence`` added to the end of the POINTS paragraph."""
    text = OPINION_DOC.text
    end = text.find("\n\n", text.index(POINTS))
    end = len(text) if end < 0 else end
    return Document.from_text(f"{text[:end]} {sentence}{text[end:]}", id="doc_neighbour")


async def test_could_not_verify_is_reused_until_its_paragraph_changes(tmp_path: Path):
    cache = VerdictCache(tmp_path)
    await FactCheckAgent(verdict_cache=cache).run(_open_review(OPINION_DOC))

    same = _open_review(OPINION_DOC)
    result = await FactCheckAgent(verdict_cache=cache).run(same)
    assert verdicts(result)["c_points"].verdict is Verdict.UNSUPPORTED
    [finding] = result.findings
    assert finding.severity is Severity.CONSIDER  # still "could not verify"
    assert same.llm.calls == []

    # A source added next to the claim is exactly what should trigger a new check.
    sourced = _open_review(_with_neighbour("See https://www.premierleague.com/tables."))
    await FactCheckAgent(verdict_cache=cache).run(sourced)
    assert sourced.llm.calls


async def test_could_not_verify_is_not_stored_when_pages_could_not_be_read(tmp_path: Path):
    cache = VerdictCache(tmp_path)
    ctx = _open_review(OPINION_DOC, fetcher=FakeFetcher({}))
    await FactCheckAgent(verdict_cache=cache).run(ctx)
    assert _entries(tmp_path) == []


async def test_could_not_verify_is_not_stored_when_the_budget_ran_out(tmp_path: Path):
    cache = VerdictCache(tmp_path)
    ctx = _open_review(OPINION_DOC)
    ctx.budget = Budget(max_search_calls=1)
    ctx.meter = BudgetMeter(ctx.budget)
    ctx.llm = _open_claim_llm(
        **{
            "factcheck.queries": {"queries": ["first query", "second query"]},
            "factcheck.assess": {
                "sources": [src(GEN_URL, "irrelevant")],
                "next_step": "refine",
                "next_query": "second query",
            },
        }
    )
    result = await FactCheckAgent(verdict_cache=cache).run(ctx)
    assert verdicts(result)["c_points"].verdict is Verdict.UNSUPPORTED
    assert _entries(tmp_path) == []


async def test_a_verified_claim_survives_an_edit_beside_it(tmp_path: Path):
    cache = VerdictCache(tmp_path)
    await _first_review(cache)
    doc = _with_neighbour("That is my view, anyway.")
    llm = FakeLLM()
    ctx = make_context(doc, ledger=_ledger(doc, POINTS, "c_points"), llm=llm)
    result = await FactCheckAgent(verdict_cache=cache).run(ctx)
    assert verdicts(result)["c_points"].verdict is Verdict.VERIFIED
    assert llm.calls == []


async def test_a_settled_verdict_is_reused_at_any_depth(tmp_path: Path):
    cache = VerdictCache(tmp_path)
    await _first_review(cache)  # researched deep
    llm = FakeLLM()
    ctx = make_context(ledger=_ledger(OPINION_DOC, POINTS, "c_points"), llm=llm)
    result = await FactCheckAgent(verdict_cache=cache, default_deep_claims=0).run(ctx)
    assert verdicts(result)["c_points"].verdict is Verdict.VERIFIED
    assert llm.calls == []


def test_own_context_adds_earlier_sentences_only_when_the_claim_leans_on_them():
    text = "The Cup\n\nSpain played Italy. Spain won 4-0. They scored early. Fans sang."
    doc = Document.from_text(text)

    def context(quote: str, standalone: str = "") -> str:
        claim = claim_for(doc, quote, ClaimType.FACTUAL, 0.5, id="c").model_copy(
            update={"standalone": standalone}
        )
        return own_context(text, claim)

    assert context("Spain won 4-0", "Spain won 4-0.") == "Spain won 4-0."
    leaning = "The Cup\nSpain played Italy. Spain won 4-0. They scored early."
    assert context("They scored early", "Spain scored early.") == leaning
    assert context("They scored early") == leaning  # a pronoun, even with no restatement


async def test_a_claim_stopped_by_a_provider_error_is_not_cached(tmp_path: Path):
    cache = VerdictCache(tmp_path)
    ctx = make_context(
        ledger=_ledger(OPINION_DOC, POINTS, "c_points"),
        llm=_verifying_llm(),
        search=FakeSearch(error=AuthError("search: API key rejected (HTTP 401)")),
    )
    result = await FactCheckAgent(verdict_cache=cache).run(ctx)
    assert verdicts(result)["c_points"].verdict is Verdict.UNCHECKED
    assert _entries(tmp_path) == []


async def test_an_edited_claim_is_checked_again(tmp_path: Path):
    cache = VerdictCache(tmp_path)
    await _first_review(cache)

    edited_quote = POINTS.replace("99 points", "98 points")
    doc = Document.from_text(OPINION_DOC.text.replace(POINTS, edited_quote), id="doc_edit")
    llm = _verifying_llm()
    ctx = make_context(
        doc,
        ledger=_ledger(doc, edited_quote, "c_points"),
        llm=llm,
        search=_points_search(),
        fetcher=_points_fetcher(),
    )
    await FactCheckAgent(verdict_cache=cache).run(ctx)
    assert [c.tag for c in llm.calls][:1] == ["factcheck.queries"]


async def test_an_edit_to_the_paragraph_checks_a_flagged_claim_again(tmp_path: Path):
    cache = VerdictCache(tmp_path)

    def context(doc: Document):
        return make_context(
            doc,
            ledger=_ledger(doc, GOALS, "c_goals"),
            llm=FakeLLM(
                {
                    "factcheck.retry": NO_NEW_QUERY,
                    "factcheck.queries": {"queries": ["most goals from high press 2019-20"]},
                    "factcheck.assess": assess(
                        src(STATS_A, "contradicts", STATS_A_TEXT),
                        src(STATS_B, "contradicts", STATS_B_TEXT),
                    ),
                    "factcheck.judge": judge("wrong", 0.85),
                }
            ),
            search=FakeSearch({"press": [hit(STATS_A), hit(STATS_B, rank=2)]}),
            fetcher=FakeFetcher(dict({STATS_A: STATS_A_TEXT, STATS_B: STATS_B_TEXT}.items())),
        )

    await FactCheckAgent(verdict_cache=cache).run(context(OPINION_DOC))
    start = OPINION_DOC.text.rfind("\n\n", 0, OPINION_DOC.text.index(GOALS)) + 2
    text = OPINION_DOC.text[:start] + "Plainly, " + OPINION_DOC.text[start:]
    edited = context(Document.from_text(text, id="doc_context"))
    await FactCheckAgent(verdict_cache=cache).run(edited)
    assert edited.llm.calls


async def test_an_expired_verdict_is_checked_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cache = VerdictCache(tmp_path, ttl_hours=24)
    await _first_review(cache)
    later = utcnow() + timedelta(hours=25)
    monkeypatch.setattr(cache_module, "utcnow", lambda: later)

    llm = _verifying_llm()
    ctx = make_context(
        ledger=_ledger(OPINION_DOC, POINTS, "c_points"),
        llm=llm,
        search=_points_search(),
        fetcher=_points_fetcher(),
    )
    await FactCheckAgent(verdict_cache=cache).run(ctx)
    assert llm.calls


async def test_an_unreadable_verdict_entry_is_ignored(tmp_path: Path):
    cache = VerdictCache(tmp_path)
    await _first_review(cache)
    _corrupt(tmp_path)

    llm = _verifying_llm()
    ctx = make_context(
        ledger=_ledger(OPINION_DOC, POINTS, "c_points"),
        llm=llm,
        search=_points_search(),
        fetcher=_points_fetcher(),
    )
    result = await FactCheckAgent(verdict_cache=cache).run(ctx)
    assert llm.calls
    assert verdicts(result)["c_points"].verdict is Verdict.VERIFIED


async def test_without_a_cache_every_review_researches(tmp_path: Path):
    for _ in range(2):
        llm = _verifying_llm()
        ctx = make_context(
            ledger=_ledger(OPINION_DOC, POINTS, "c_points"),
            llm=llm,
            search=_points_search(),
            fetcher=_points_fetcher(),
        )
        await FactCheckAgent().run(ctx)
        assert llm.calls


class _ModelLLM(FakeLLM):
    def __init__(self, model: str) -> None:
        super().__init__()
        self.model = model

    def model_for(self, tier: object) -> str:
        return self.model


def test_the_key_covers_model_profile_and_depth():
    ledger = _ledger(OPINION_DOC, POINTS, "c_points")
    claim = ledger.get("c_points").claim
    base = make_context(ledger=ledger, llm=_ModelLLM("model-a"))
    key = verdict_key(base, claim, deep=True, check_support=False)
    assert key == verdict_key(base, claim, deep=True, check_support=False)
    other_model = make_context(ledger=ledger, llm=_ModelLLM("model-b"))
    other_profile = make_context(ledger=ledger, llm=_ModelLLM("model-a"))
    other_profile.profile = Profile.DESIGN_DOC
    assert (
        len(
            {
                key,
                verdict_key(other_model, claim, deep=True, check_support=False),
                verdict_key(other_profile, claim, deep=True, check_support=False),
                verdict_key(base, claim, deep=False, check_support=False),
                verdict_key(base, claim, deep=True, check_support=True),
            }
        )
        == 5
    )
    assert len(prompt_version()) == 16


def test_moving_assessment_to_another_tier_changes_the_key():
    ledger = _ledger(OPINION_DOC, POINTS, "c_points")
    claim = ledger.get("c_points").claim
    base = make_context(ledger=ledger, llm=_ModelLLM("model-a"))
    key = verdict_key(base, claim, deep=True, check_support=False)
    queries_moved = _ModelLLM("model-a")
    queries_moved.tag_tiers = {"factcheck.queries": "cheap"}  # type: ignore[attr-defined]
    assess_moved = _ModelLLM("model-a")
    assess_moved.tag_tiers = {"factcheck.assess": "cheap"}  # type: ignore[attr-defined]
    same = make_context(ledger=ledger, llm=queries_moved)
    other = make_context(ledger=ledger, llm=assess_moved)
    assert verdict_key(same, claim, deep=True, check_support=False) == key
    assert verdict_key(other, claim, deep=True, check_support=False) != key


def test_the_key_sees_the_model_behind_the_orchestrators_wrapper():
    ledger = _ledger(OPINION_DOC, POINTS, "c_points")
    claim = ledger.get("c_points").claim
    keys = set()
    for model in ("model-a", "model-b"):
        ctx = make_context(ledger=ledger)
        ctx.llm = WatchedLLM(_ModelLLM(model), AuthWatch())
        keys.add(verdict_key(ctx, claim, deep=True, check_support=False))
    assert len(keys) == 2


async def test_a_cached_search_costs_no_search_budget(tmp_path: Path):
    inner = _points_search()
    cached = CachingSearchClient(inner, tmp_path, provider="fake")
    await cached.search(QUERY, k=5)  # an earlier review stored it
    assert inner.queries == [QUERY]

    ctx = make_context(
        ledger=_ledger(OPINION_DOC, POINTS, "c_points"),
        llm=_verifying_llm(),
        fetcher=_points_fetcher(),
    )
    ctx.search = cached
    result = await FactCheckAgent().run(ctx)

    assert verdicts(result)["c_points"].verdict is Verdict.VERIFIED
    assert inner.queries == [QUERY]  # the provider was not called again
    assert ctx.meter.used.search_calls == 0
    assert result.usage.search_calls == 0
    [search_step] = [s for s in steps(result) if s.step.action is ResearchAction.SEARCH]
    assert search_step.step.input == QUERY
