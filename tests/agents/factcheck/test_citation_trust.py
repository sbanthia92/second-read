"""Citations that show what they prove, and statistics that have no source."""

from __future__ import annotations

from typing import Any

import pytest

from secondread.agents.factcheck import FactCheckAgent
from secondread.agents.factcheck.sources import (
    checked_shows,
    has_checkable_detail,
    is_statistic,
    needs_a_source,
    with_context,
)
from secondread.contracts import (
    AgentResult,
    ClaimBudget,
    ClaimLedger,
    ClaimType,
    Document,
    Evidence,
    ExecutionPlan,
    Profile,
    Severity,
    Verdict,
)
from secondread.testing.fakes import FakeFetcher, FakeLLM, FakeSearch, make_context
from secondread.testing.samples import claim_for
from tests.agents.factcheck.test_agent import (
    NO_NEW_QUERY,
    POINTS,
    assess,
    hit,
    judge,
    ledger_of,
    src,
    verdicts,
)

BBC = "https://www.bbc.com/sport/football/1"
BLOG = "https://blog.example.com/a"
RIGHT = "Liverpool finished the 2019-20 Premier League season on 99 points."
OTHER_SEASON = "Liverpool finished the 2018-19 Premier League season on 97 points."


async def _check(
    judgment: dict[str, Any], *, plan: ExecutionPlan | None = None
) -> tuple[AgentResult, FakeLLM]:
    llm = FakeLLM(
        {
            "factcheck.retry": NO_NEW_QUERY,
            "factcheck.queries": {"queries": ["liverpool points"]},
            "factcheck.assess": assess(
                src(BBC, "supports", RIGHT), src(BLOG, "contradicts", OTHER_SEASON)
            ),
            "factcheck.judge": judgment,
        }
    )
    ctx = make_context(
        ledger=ledger_of((POINTS, 0.6, "c1")),
        llm=llm,
        search=FakeSearch(default=[hit(BBC), hit(BLOG, rank=2)]),
        fetcher=FakeFetcher({BBC: RIGHT, BLOG: OTHER_SEASON}),
        plan=plan,
    )
    return await FactCheckAgent().run(ctx), llm


# -- what gets cited -----------------------------------------------------------------


async def test_sources_the_judge_turned_down_on_one_side_do_not_come_back() -> None:
    result, _ = await _check(judge("unsupported", 0.4, cites=[BBC]))
    assert [e.url for e in verdicts(result)["c1"].evidence] == [BBC]


async def test_an_open_claim_cites_nothing_when_the_judge_found_nothing_relevant() -> None:
    result, _ = await _check(judge("unsupported", 0.4))
    assert verdicts(result)["c1"].evidence == []


async def test_each_source_carries_the_point_it_shows() -> None:
    citations = [
        {"url": BBC, "shows": "Liverpool finished on 99 points"},
        {"url": BLOG, "shows": "  "},
    ]
    result, _ = await _check({**judge("unsupported", 0.4), "citations": citations})
    [evidence] = verdicts(result)["c1"].evidence
    assert (evidence.url, evidence.shows) == (BBC, "Liverpool finished on 99 points")


def test_a_label_with_a_number_the_source_does_not_state_is_blanked() -> None:
    evidence = Evidence(url=BBC, title="wal_sender_timeout (18)", excerpt="The default is 60.")
    assert checked_shows(" the default\nis 60 in 18 ", evidence) == "the default is 60 in 18"
    assert checked_shows("the default is 30", evidence) == ""


async def test_the_judge_runs_even_when_research_spent_the_claim_allowance() -> None:
    # Enough for the assessment, not for the judge on top.
    budget = ClaimBudget(max_iterations=1, max_search_calls=1, max_tokens=2_900)
    plan = ExecutionPlan(
        profile=Profile.OPINION, agents=["factcheck"], claim_budgets={"c1": budget}
    )
    result, llm = await _check(judge("unsupported", 0.4, cites=[BBC]), plan=plan)
    tags = [c.tag for c in llm.calls]
    assert "factcheck.assess" in tags and "factcheck.judge" in tags
    assert "without a final judgment" not in verdicts(result)["c1"].note


# -- short excerpts --------------------------------------------------------------------

DOCS = (
    "Replication settings.\nmax_replication_slots sets how many slots the server supports. "
    "The default is 10.\nmax_wal_senders sets how many senders may run. The default is 10."
)


def test_a_short_excerpt_is_led_by_the_sentence_naming_its_subject() -> None:
    claim = "The default for max_replication_slots is 10."
    assert with_context("The default is 10.", DOCS, claim) == (
        "max_replication_slots sets how many slots the server supports. The default is 10."
    )


def test_an_excerpt_is_left_alone_when_context_would_be_a_guess() -> None:
    twice = "Slots matter. The default is 10.\nSlots again. The default is 10."
    assert with_context("The default is 10.", twice, "Slots default to 10.") == "The default is 10."
    assert with_context("The default is 10.", DOCS, "Football is fun.") == "The default is 10."
    long = "Liverpool finished the league season with a record points total."
    assert with_context(long, f"Klopp smiled. {long}", "Klopp won the league.") == long


# -- statistics ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Nine out of ten web applications never exceed 100 concurrent writers.",
        "Rewritten systems have 80% fewer defects than the code they replace.",
        "The reporting queries will run three times faster on the new server.",
        "Asynchronous I/O makes sequential scans three times faster.",
        "Rate limiting will reduce our infrastructure bill by a third.",
        "Teams that lose the final take an average of six years to come back up.",
    ],
)
def test_statistics_need_a_source(text: str) -> None:
    assert needs_a_source(text)


@pytest.mark.parametrize(
    "text",
    [
        "PostgreSQL 18 was released on 25 September 2025.",
        "Spain won 2-0 in the second half of extra time.",
        "Our error rate fell 40% after the change.",
        "Two other defaults moved at the same time.",
    ],
)
def test_plain_facts_and_the_authors_own_numbers_do_not(text: str) -> None:
    assert not needs_a_source(text)


def test_a_linked_statistic_has_a_source() -> None:
    text = "70% of teams do this."
    assert is_statistic(text)
    assert not needs_a_source(text, "[70% of teams do this](https://example.org/survey).")


def test_a_claim_about_most_people_is_checkable_but_advice_is_not() -> None:
    assert has_checkable_detail("Most former players rank them above the 1990s side.")
    assert not has_checkable_detail("Most teams should stop putting the upgrade off.")


STAT = "Rewritten systems have 80% fewer defects than the code they replace."
DATE = "The rewrite began in 2019."


async def _unsourced(text: str, *, pages: dict[str, str]) -> AgentResult:
    document = Document.from_text(text)
    ledger = ClaimLedger()
    ledger.add_claim(claim_for(document, text, ClaimType.SUPPORTING, 0.6, id="c1"))
    ctx = make_context(
        document=document,
        ledger=ledger,
        llm=FakeLLM(
            {
                "factcheck.retry": NO_NEW_QUERY,
                "factcheck.queries": {"queries": ["rewrite defects"]},
                "factcheck.assess": assess(src(BLOG, "irrelevant")),
            }
        ),
        search=FakeSearch(default=[hit(BLOG)]),
        fetcher=FakeFetcher({**pages}),
    )
    return await FactCheckAgent().run(ctx)


PAGE = "Rewritten systems replace code. The rewrite began. Defects happen."


async def test_an_unsourced_statistic_is_a_must_fix() -> None:
    [finding] = (await _unsourced(STAT, pages={BLOG: PAGE})).findings
    assert finding.severity is Severity.UNSUPPORTED
    assert "no source" in finding.message and "contradict" not in finding.message


async def test_other_unconfirmed_claims_stay_could_not_verify() -> None:
    [finding] = (await _unsourced(DATE, pages={BLOG: PAGE})).findings
    assert finding.severity is Severity.CONSIDER


async def test_a_statistic_is_not_flagged_when_no_page_could_be_read() -> None:
    result = await _unsourced(STAT, pages={})
    assert verdicts(result)["c1"].verdict is not Verdict.WRONG
    assert all(f.severity is Severity.CONSIDER for f in result.findings)


async def test_statistics_are_checked_before_the_cap_cuts_the_list() -> None:
    document = Document.from_text(f"{DATE} {STAT}")
    ledger = ClaimLedger()
    ledger.add_claim(claim_for(document, DATE, ClaimType.FACTUAL, 0.9, id="date"))
    ledger.add_claim(claim_for(document, STAT, ClaimType.SUPPORTING, 0.2, id="stat"))
    ctx = make_context(
        document=document,
        ledger=ledger,
        llm=FakeLLM({"factcheck.retry": NO_NEW_QUERY, "factcheck.assess": assess()}),
        search=FakeSearch(default=[hit(BLOG)]),
        fetcher=FakeFetcher({BLOG: PAGE}),
    )
    result = await FactCheckAgent(max_claims=1, default_deep_claims=0).run(ctx)
    notes = {cid: v.note for cid, v in verdicts(result).items()}
    assert notes["date"].startswith("Not checked") and not notes["stat"].startswith("Not checked")
