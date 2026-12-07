"""The verdict line: unverified claims must never read as a clean bill of health."""

from __future__ import annotations

from secondread.contracts import AgentName, Finding, Severity
from secondread.orchestrator.assemble import verdict_line
from tests.orchestrator.builders import finding


def _many(prefix: str, agent: str, severity: Severity, n: int) -> list[Finding]:
    return [finding(f"{prefix}{i}", agent, severity) for i in range(n)]


FC = AgentName.FACTCHECK.value
DA = AgentName.DEVILS_ADVOCATE.value
UNVERIFIED = _many("u", FC, Severity.CONSIDER, 15)
REBUTTALS = _many("r", DA, Severity.STRONG_REBUTTAL, 4)


def test_unverified_claims_block_nearly_ready():
    # Issue 46: this read "Nearly ready: no factual problems found; ...".
    assert verdict_line(REBUTTALS + UNVERIFIED) == (
        "Needs fact-checking: 15 claims could not be verified. "
        "Also address 4 strong counter-arguments."
    )


def test_unverified_claims_alone_block_ready():
    assert verdict_line(UNVERIFIED) == "Needs fact-checking: 15 claims could not be verified."
    one = UNVERIFIED[:1]
    assert verdict_line(one) == "Needs fact-checking: 1 claim could not be verified."


def test_unverified_with_partial_review_says_both():
    assert verdict_line(UNVERIFIED[:2], partial=True) == (
        "Needs fact-checking: 2 claims could not be verified. Partial review: see notes."
    )


def test_errors_still_lead_and_count_unverified():
    errors = [finding("e1", FC, Severity.FACTUAL_ERROR)]
    assert verdict_line(errors + UNVERIFIED[:3]) == (
        "Not ready: 1 factual error to fix. 3 claims could not be verified."
    )


def test_heuristic_consider_findings_are_not_unverified_claims():
    hunch = [finding("h1", FC, Severity.CONSIDER, heuristic=True)]
    assert verdict_line(hunch) == "Ready: only minor suggestions."


def test_fully_checked_reviews_keep_their_verdicts():
    assert verdict_line(REBUTTALS) == (
        "Nearly ready: no factual problems found; address 4 strong counter-arguments."
    )
    assert verdict_line([]) == "Ready: no issues found."
