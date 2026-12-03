"""Disputed numbers, time-sensitive figures and corrections backed by evidence."""

from __future__ import annotations

from typing import Any

from secondread.agents.factcheck import FactCheckAgent
from secondread.agents.factcheck.sources import (
    contested_numbers,
    correction_backed,
    disputed_numbers,
)
from secondread.contracts import Evidence, ResearchAction, Severity, Verdict
from secondread.testing.fakes import FakeFetcher, FakeLLM, FakeSearch, make_context
from tests.agents.factcheck.test_agent import (
    NO_NEW_QUERY,
    POINTS,
    assess,
    hit,
    judge,
    ledger_of,
    src,
    steps,
    verdicts,
)

BBC = "https://www.bbc.com/sport/football/53000001"
BLOG = "https://someblog.example.com/liverpool-title"
CONTRA = "Liverpool won the 2019-20 Premier League with 97 points."
CONFIRMS = "Liverpool won the 2019-20 Premier League title."


def ev(excerpt: str, url: str = "https://example.org/a", title: str = "") -> Evidence:
    return Evidence(url=url, title=title, excerpt=excerpt)


# -- pure rules -------------------------------------------------------------------


def test_disputed_numbers_are_the_ones_the_contradiction_does_not_repeat() -> None:
    claim = "On 2 September 2026 the Commons passed it by 431 votes to 102."
    record = ev("Third Reading Ayes 411 Noes 102 Division 64: held on 2 September 2026")
    assert disputed_numbers(claim, [record]) == {"431"}
    assert disputed_numbers("A claim with no numbers.", [record]) == set()


def test_confirming_other_parts_does_not_contest_a_disputed_count() -> None:
    claim = "Arsenal's 1-1 draw on 19 September drew 39,853 to the Emirates."
    wiki = ev("29,853 (vs Manchester United, WSL, 19 September 2026)")
    date_only = ev("Arsenal 1-1 Manchester United, 19 September")
    assert contested_numbers(claim, [date_only], [wiki]) is False
    backs_claim = ev("A crowd of 39,853 watched the draw.")
    assert contested_numbers(claim, [backs_claim], [wiki]) is True
    # Not a numeric dispute: the model's reading stands.
    assert contested_numbers("Glasner managed Palace.", [], [ev("Hodgson managed Palace.")]) is None


def test_a_correction_must_be_stated_by_a_cited_excerpt() -> None:
    claim = "Only Oliver Glasner at Crystal Palace in 2017 endured a worse start at 10-0."
    hodgson = ev("Roy Hodgson's Crystal Palace lost their first three games 10-0 in 2017.")
    assert correction_backed("It was Roy Hodgson, not Oliver Glasner.", claim, [hodgson])
    # Only numbers are checked: names and wording vary too much to compare.
    assert correction_backed("PostgreSQL's documented manager is Hodgson.", claim, [hodgson])
    assert correction_backed("The manager named is wrong.", claim, [])
    # A new number must appear in the evidence.
    assert not correction_backed("The aggregate was 12-0.", claim, [hodgson])
    slots = "The default value of max_replication_slots is 20, which leaves plenty of room."
    docs = ev("The default is 10.", title="PostgreSQL Documentation: max_replication_slots")
    assert correction_backed("PostgreSQL's default for max_replication_slots is 10.", slots, [docs])
    assert not correction_backed("The default is 16.", slots, [docs])


# -- the agent ----------------------------------------------------------------------


def _run(judgment: dict[str, Any]) -> Any:
    llm = FakeLLM(
        {
            "factcheck.retry": NO_NEW_QUERY,
            "factcheck.queries": {"queries": ["liverpool 2019-20 points"]},
            "factcheck.assess": assess(
                src(BBC, "contradicts", CONTRA), src(BLOG, "supports", CONFIRMS)
            ),
            "factcheck.judge": judgment,
        }
    )
    ctx = make_context(
        ledger=ledger_of((POINTS, 0.6, "c1")),
        llm=llm,
        search=FakeSearch(default=[hit(BBC), hit(BLOG, rank=2)]),
        fetcher=FakeFetcher({BBC: CONTRA, BLOG: CONFIRMS}),
    )
    return FactCheckAgent().run(ctx)


async def test_one_reputable_source_settles_a_disputed_number_despite_partial_support() -> None:
    # The model marks it contested because the blog confirms the season and
    # the title; the blog does not state 99, so code treats it as uncontested.
    result = await _run(
        {**judge("wrong", 0.85, correction="Liverpool finished on 97 points."), "contested": True}
    )
    verdict = verdicts(result)["c1"]
    assert verdict.verdict is Verdict.WRONG
    [finding] = [f for f in result.findings if f.severity is Severity.FACTUAL_ERROR]
    assert finding.suggestion == "Liverpool finished on 97 points."


async def test_a_time_sensitive_figure_is_not_called_wrong() -> None:
    result = await _run(
        {
            **judge("wrong", 0.85, correction="It was 97."),
            "contested": False,
            "time_sensitive": True,
        }
    )
    verdict = verdicts(result)["c1"]
    assert verdict.verdict is Verdict.UNSUPPORTED
    assert "changes over time" in verdict.note
    [finding] = result.findings
    assert finding.severity is Severity.CONSIDER  # could not verify, not must-fix


async def test_an_unbacked_correction_is_dropped_but_the_verdict_stands() -> None:
    result = await _run(
        {**judge("wrong", 0.85, correction="Liverpool finished on 95 points."), "contested": False}
    )
    assert verdicts(result)["c1"].verdict is Verdict.WRONG
    [finding] = [f for f in result.findings if f.severity is Severity.FACTUAL_ERROR]
    # No invented value; the finding still tells the author what to do.
    assert finding.suggestion == "Correct this to match the cited sources."
    checks = [s for s in steps(result, "c1") if s.step.input == "correction check"]
    assert checks and checks[0].step.action is ResearchAction.ASSESS
