"""Real reviews of one- and two-line fixtures (tests 1-5 and 13 of issue #51).

Assertions are on structure (verdicts, sources, sections), never on wording.
"""

from __future__ import annotations

import pytest

from secondread.contracts import Profile, Severity, Verdict
from tests.integration import fixtures as fx
from tests.integration.helpers import (
    ANTHROPIC_KEY,
    TAVILY_KEY,
    agents_failed,
    all_findings,
    describe,
    entries_in,
    findings_in,
    require,
    review,
    review_env,
    verdicts,
)

pytestmark = pytest.mark.integration


async def test_01_true_claim_is_verified_with_a_source() -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY))
    doc, report = await review(fx.TRUE_CLAIM, Profile.OPINION, env, label="true claim")
    entries = entries_in(report, doc, fx.TRUE_CLAIM)
    verified = [e for e in entries if e.verdict is Verdict.VERIFIED]
    assert verified, describe(report)
    assert all(e.verdict_evidence for e in verified), describe(report)
    assert all(ev.url.startswith(("http://", "https://")) for ev in verified[0].verdict_evidence)
    assert not report.must_fix, describe(report)
    assert not agents_failed(report), describe(report)


async def test_02_false_claim_is_must_fix_with_a_source() -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY))
    doc, report = await review(fx.FALSE_CLAIM, Profile.OPINION, env, label="false claim")
    assert Verdict.WRONG in verdicts(entries_in(report, doc, fx.FALSE_CLAIM)), describe(report)
    errors = [
        f
        for f in findings_in(report.must_fix, doc, fx.FALSE_CLAIM)
        if f.severity is Severity.FACTUAL_ERROR
    ]
    assert errors, describe(report)
    assert all(f.evidence for f in errors), describe(report)
    assert not report.verdict_line.startswith("Ready"), describe(report)


async def test_03_opinion_is_not_fact_checked() -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY))
    _doc, report = await review(fx.OPINION, Profile.OPINION, env, label="opinion")
    checked = {Verdict.VERIFIED, Verdict.WRONG, Verdict.UNSUPPORTED}
    assert not verdicts(report.ledger.entries.values()) & checked, describe(report)
    assert not any(
        step.agent == "factcheck"
        for e in report.ledger.entries.values()
        for step in e.research_trail
    ), describe(report)
    assert not report.must_fix, describe(report)
    assert not report.unverified, describe(report)


async def test_04_contradicting_lines_are_caught_without_search() -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY))
    doc, report = await review(fx.CONTRADICTION, Profile.OPINION, env, label="contradiction")
    # A finding on either line that cites no retrieved source was caught from
    # the text alone. Originality findings are heuristics about wording.
    flagged = [
        f
        for sentence in (fx.CONTRADICTION_A, fx.CONTRADICTION_B)
        for f in findings_in(all_findings(report), doc, sentence)
        if f.agent != "originality" and not f.evidence
    ]
    assert flagged, describe(report)


async def test_05_one_true_and_one_false_line_are_both_handled() -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY))
    doc, report = await review(fx.MIXED, Profile.OPINION, env, label="true + false")
    true_entries = entries_in(report, doc, fx.MIXED_TRUE)
    false_entries = entries_in(report, doc, fx.MIXED_FALSE)
    assert any(e.verdict is Verdict.VERIFIED and e.verdict_evidence for e in true_entries), (
        describe(report)
    )
    assert any(e.verdict is Verdict.WRONG and e.verdict_evidence for e in false_entries), describe(
        report
    )
    assert findings_in(report.must_fix, doc, fx.MIXED_FALSE), describe(report)
    assert not findings_in(report.must_fix, doc, fx.MIXED_TRUE), describe(report)


@pytest.mark.parametrize(
    ("profile", "text"),
    [
        (Profile.OPINION, fx.TRUE_CLAIM),
        (Profile.DESIGN_DOC, fx.DESIGN_DOC),
        (Profile.AUTO, fx.OPINION),
    ],
    ids=["opinion", "design_doc", "auto"],
)
async def test_13_each_profile_runs(profile: Profile, text: str) -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY))
    _doc, report = await review(text, profile, env, label=f"profile {profile.value}")
    if profile is Profile.AUTO:
        assert report.profile in {Profile.OPINION, Profile.DESIGN_DOC}, describe(report)
    else:
        assert report.profile is profile, describe(report)
    assert report.verdict_line, describe(report)
    assert report.ledger.entries, describe(report)
    assert not agents_failed(report), describe(report)


async def test_14_cve_and_rfc_claims_are_checked_against_the_official_records() -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY))
    doc, report = await review(fx.RECORDS, Profile.OPINION, env, label="cve + rfc")
    cve_entries = entries_in(report, doc, fx.RECORD_CVE)
    rfc_entries = entries_in(report, doc, fx.RECORD_RFC)
    nvd = [
        e
        for e in cve_entries
        if e.verdict is Verdict.WRONG
        and any(ev.url.startswith("https://nvd.nist.gov/") for ev in e.verdict_evidence)
    ]
    assert nvd, describe(report)
    assert any(
        ev.url.startswith("https://www.rfc-editor.org/")
        for e in rfc_entries
        for ev in e.verdict_evidence
    ), describe(report)
    assert findings_in(report.must_fix, doc, fx.RECORD_CVE), describe(report)
