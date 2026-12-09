"""The second judgment for verdicts that are not clean (#20), with fakes."""

from __future__ import annotations

from typing import Any

from secondread.agents.factcheck import FactCheckAgent
from secondread.agents.factcheck.research import MIXED_EVIDENCE_NOTE
from secondread.contracts import AgentResult, ClaimLedger, ProviderError, Severity, Verdict
from secondread.testing.fakes import FakeFetcher, FakeLLM, FakeSearch, make_context
from tests.agents.factcheck.test_agent import (
    GOALS,
    NO_NEW_QUERY,
    POINTS,
    STATS_A,
    STATS_A_TEXT,
    STATS_B,
    STATS_B_TEXT,
    assert_applies,
    assess,
    hit,
    judge,
    ledger_of,
    src,
    steps,
    verdicts,
)

BBC_URL = "https://www.bbc.co.uk/sport/football/liverpool-2019-20"
BBC_TEXT = "Liverpool won the 2019-20 Premier League title with 99 points."
BLOG_URL = "https://blog.example.com/liverpool-points"
BLOG_TEXT = "Liverpool finished on 99 points in 2019-20, a club record."


async def run(
    ledger: ClaimLedger,
    judge_replies: Any,
    assessment: dict[str, Any],
    pages: dict[str, str],
    *,
    double_judge: bool = True,
    query: str = "liverpool points",
) -> tuple[AgentResult, FakeLLM, FakeSearch, FakeFetcher]:
    llm = FakeLLM(
        {
            "factcheck.retry": NO_NEW_QUERY,
            "factcheck.queries": {"queries": [query]},
            "factcheck.assess": assessment,
            "factcheck.judge": judge_replies,
        }
    )
    search = FakeSearch({query.split()[0]: [hit(url, rank=i + 1) for i, url in enumerate(pages)]})
    fetcher = FakeFetcher(dict(pages.items()))
    ctx = make_context(ledger=ledger, llm=llm, search=search, fetcher=fetcher)
    result = await FactCheckAgent(double_judge=double_judge).run(ctx)
    assert_applies(result, ledger)
    return result, llm, search, fetcher


def second_judgment_steps(result: AgentResult) -> list[str]:
    return [s.step.summary for s in steps(result) if s.step.input == "second judgment"]


# -- clean verdicts get no extra call -------------------------------------------


async def test_clean_wrong_is_judged_once():
    ledger = ledger_of((GOALS, 0.8, "c_goals"))
    result, llm, *_ = await run(
        ledger,
        judge("wrong", 0.85),
        assess(
            src(STATS_A, "contradicts", STATS_A_TEXT),
            src(STATS_B, "contradicts", STATS_B_TEXT),
        ),
        {STATS_A: STATS_A_TEXT, STATS_B: STATS_B_TEXT},
        query="press goals",
    )
    assert verdicts(result)["c_goals"].verdict is Verdict.WRONG
    assert len(llm.calls_for("factcheck.judge")) == 1
    assert second_judgment_steps(result) == []


async def test_clean_verified_is_judged_once():
    ledger = ledger_of((POINTS, 0.6, "c_points"))
    result, llm, *_ = await run(
        ledger,
        judge("verified", 0.9),
        assess(src(BBC_URL, "supports", BBC_TEXT), src(BLOG_URL, "supports", BLOG_TEXT)),
        {BBC_URL: BBC_TEXT, BLOG_URL: BLOG_TEXT},
    )
    assert verdicts(result)["c_points"].verdict is Verdict.VERIFIED
    assert len(llm.calls_for("factcheck.judge")) == 1


# -- verdicts that are not clean ------------------------------------------------


async def test_agreeing_second_judgment_keeps_the_verdict():
    ledger = ledger_of((POINTS, 0.6, "c_points"))
    # One reputable source: verified under the relaxed rule, which is not clean.
    reply = judge("verified", 0.9)
    on, llm_on, search_on, _ = await run(
        ledger, reply, assess(src(BBC_URL, "supports", BBC_TEXT)), {BBC_URL: BBC_TEXT}
    )
    off, llm_off, *_ = await run(
        ledger,
        reply,
        assess(src(BBC_URL, "supports", BBC_TEXT)),
        {BBC_URL: BBC_TEXT},
        double_judge=False,
    )
    assert len(llm_on.calls_for("factcheck.judge")) == 2
    assert len(llm_off.calls_for("factcheck.judge")) == 1
    v_on, v_off = verdicts(on)["c_points"], verdicts(off)["c_points"]
    assert (v_on.verdict, v_on.confidence, v_on.note) == (
        v_off.verdict,
        v_off.confidence,
        v_off.note,
    )
    assert v_on.verdict is Verdict.VERIFIED
    assert second_judgment_steps(on) == ["A second judgment of the same evidence agreed: verified."]
    # Same evidence: no new search or fetch for the second judgment.
    assert len(search_on.queries) == 1
    assert len(llm_on.calls_for("factcheck.assess")) == 1
    # Both judge calls saw the same messages.
    first, second = llm_on.calls_for("factcheck.judge")
    assert first.messages == second.messages


async def test_disagreeing_judgments_make_the_claim_unsupported_and_mixed():
    ledger = ledger_of((POINTS, 0.6, "c_points"))
    result, _, search, _ = await run(
        ledger,
        [judge("verified", 0.9), judge("unsupported", 0.4)],
        assess(src(BBC_URL, "supports", BBC_TEXT)),
        {BBC_URL: BBC_TEXT},
    )
    verdict = verdicts(result)["c_points"]
    assert verdict.verdict is Verdict.UNSUPPORTED
    assert verdict.note == MIXED_EVIDENCE_NOTE
    assert verdict.confidence is not None and verdict.confidence <= 0.4
    assert {e.url for e in verdict.evidence} == {BBC_URL}
    [finding] = result.findings
    # Verified once, unsupported once: "could not verify", not a must-fix.
    assert finding.severity is Severity.CONSIDER
    assert "mixed" in finding.message
    assert second_judgment_steps(result) == [
        "Two judgments of the same evidence disagreed (verified vs unsupported): "
        "the evidence is mixed."
    ]
    assert len(search.queries) == 1


async def test_mixed_verdict_with_a_wrong_reading_asks_the_author_to_check():
    ledger = ledger_of((POINTS, 0.6, "c_points"))
    # One reputable contradicting source: wrong under the relaxed rule, not clean.
    page = "Liverpool won the 2019-20 Premier League with 97 points."
    result, *_ = await run(
        ledger,
        [judge("wrong", 0.8, contested=False), judge("unsupported", 0.4)],
        assess(src(BBC_URL, "contradicts", page)),
        {BBC_URL: page},
    )
    verdict = verdicts(result)["c_points"]
    assert verdict.verdict is Verdict.UNSUPPORTED
    assert verdict.note == MIXED_EVIDENCE_NOTE
    [finding] = result.findings
    assert finding.severity is Severity.UNSUPPORTED


async def test_unsupported_twice_stays_unsupported():
    ledger = ledger_of((POINTS, 0.6, "c_points"))
    result, llm, *_ = await run(
        ledger,
        judge("verified", 0.6),  # below the single-source bar: weak sourcing
        assess(src(BLOG_URL, "supports", BLOG_TEXT)),
        {BLOG_URL: BLOG_TEXT},
    )
    verdict = verdicts(result)["c_points"]
    assert verdict.verdict is Verdict.UNSUPPORTED
    assert "weak sourcing" in verdict.note
    assert len(llm.calls_for("factcheck.judge")) == 2


async def test_failed_second_judgment_keeps_the_first_verdict():
    ledger = ledger_of((POINTS, 0.6, "c_points"))
    result, *_ = await run(
        ledger,
        [judge("verified", 0.9), ProviderError("judge down")],
        assess(src(BBC_URL, "supports", BBC_TEXT)),
        {BBC_URL: BBC_TEXT},
    )
    assert verdicts(result)["c_points"].verdict is Verdict.VERIFIED
    assert result.error is None
    assert second_judgment_steps(result) == [
        "Second judgment unavailable; the first verdict stands."
    ]


async def test_no_second_judgment_without_a_first():
    ledger = ledger_of((POINTS, 0.6, "c_points"))
    result, llm, *_ = await run(
        ledger,
        ProviderError("judge down"),
        assess(src(BBC_URL, "supports", BBC_TEXT)),
        {BBC_URL: BBC_TEXT},
    )
    # The first call failed: the evidence rules decide, and nothing is retried.
    assert len(llm.calls_for("factcheck.judge")) == 1
    assert second_judgment_steps(result) == []


async def test_no_evidence_means_no_judge_call_at_all():
    ledger = ledger_of((POINTS, 0.6, "c_points"))
    result, llm, *_ = await run(
        ledger,
        judge("verified", 0.9),
        assess(src(BLOG_URL, "irrelevant")),
        {BLOG_URL: BLOG_TEXT},
    )
    assert verdicts(result)["c_points"].verdict is Verdict.UNSUPPORTED
    assert llm.calls_for("factcheck.judge") == []
