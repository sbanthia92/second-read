"""Report assembly from a resolved ledger (docs/ARCHITECTURE.md, "How a review runs", step 7)."""

from __future__ import annotations

from secondread.contracts import (
    AgentName,
    ClaimLedger,
    Document,
    Finding,
    Profile,
    Rebuttal,
    Report,
    Severity,
    Usage,
)
from secondread.orchestrator.conflicts import (
    FACT_SEVERITIES,
    all_rebuttals,
    rank_findings,
    rank_rebuttals,
)

COUNTER_CASE_SIZE = 3


def _is_originality(finding: Finding) -> bool:
    return finding.heuristic or finding.agent == AgentName.ORIGINALITY


def _has_copy_edit(finding: Finding) -> bool:
    return finding.agent == AgentName.COPYEDIT or AgentName.COPYEDIT in finding.merged_from


def counter_case(ledger: ClaimLedger, size: int = COUNTER_CASE_SIZE) -> list[Rebuttal]:
    """Top ``size`` surviving rebuttals: evidence-backed first, then by strength."""
    return rank_rebuttals(all_rebuttals(ledger))[:size]


def count_by_severity(findings: list[Finding]) -> dict[str, int]:
    """Counts keyed by ``Severity.label``, highest severity first, zeros omitted."""
    counts: dict[str, int] = {}
    for severity in sorted(Severity, reverse=True):
        n = sum(1 for f in findings if f.severity is severity)
        if n:
            counts[severity.label] = n
    return counts


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def is_unverified(finding: Finding) -> bool:
    """True for the fact-checker's "could not confirm" findings."""
    return (
        finding.agent == AgentName.FACTCHECK
        and finding.severity is Severity.CONSIDER
        and not finding.heuristic
    )


def verdict_line(findings: list[Finding], *, partial: bool = False) -> str:
    """One sentence on overall readiness.

    A partial review (an agent failed, timed out or left claims unchecked) is
    never called "ready": missing checks are not a clean bill of health.
    Neither is a review with claims the fact-checker could not confirm: a
    draft's new facts often have no coverage yet, so "could not verify" is the
    normal case for a pre-publication review and must not read as verified.
    """
    errors = sum(1 for f in findings if f.severity is Severity.FACTUAL_ERROR)
    unsupported = sum(1 for f in findings if f.severity is Severity.UNSUPPORTED)
    rebuttals = sum(1 for f in findings if f.severity is Severity.STRONG_REBUTTAL)
    structure = sum(1 for f in findings if f.severity is Severity.STRUCTURE)
    unverified = sum(1 for f in findings if is_unverified(f))
    other = []
    if rebuttals:
        other.append(_plural(rebuttals, "strong counter-argument"))
    if structure:
        other.append(_plural(structure, "structure issue"))
    if errors or unsupported:
        parts = []
        if errors:
            parts.append(_plural(errors, "factual error"))
        if unsupported:
            parts.append(_plural(unsupported, "unsupported claim"))
        line = f"Not ready: {' and '.join(parts)} to fix."
        if unverified:
            line += f" {_plural(unverified, 'claim')} could not be verified."
    elif unverified:
        line = f"Needs fact-checking: {_plural(unverified, 'claim')} could not be verified."
        if other:
            line += f" Also address {' and '.join(other)}."
    elif other:
        line = f"Nearly ready: no factual problems found; address {' and '.join(other)}."
    elif partial:
        return "Incomplete review: some checks did not run, so readiness is unknown. See notes."
    elif findings:
        line = "Ready: only minor suggestions."
    else:
        line = "Ready: no issues found."
    if partial:
        line += " Partial review: see notes."
    return line


def build_report(
    document: Document,
    profile: Profile,
    ledger: ClaimLedger,
    *,
    usage: Usage,
    notes: list[str],
    partial: bool = False,
) -> Report:
    """Assemble the ``Report`` from a ledger already run through the conflict rules.

    Sections: ``must_fix`` (factual errors, unsupported), ``counter_case`` (top 3
    rebuttals), ``should_fix`` (structure), ``polish`` (copy edits, including
    merged ones not already in a higher section), ``originality`` (heuristic
    findings). Rebuttal findings are reported through ``counter_case`` and
    ``counts``.
    """
    ranked = rank_findings(ledger.findings.values())
    must_fix: list[Finding] = []
    unverified: list[Finding] = []
    should_fix: list[Finding] = []
    polish: list[Finding] = []
    originality: list[Finding] = []
    for finding in ranked:
        if _is_originality(finding):
            originality.append(finding)
        elif finding.severity in FACT_SEVERITIES:
            must_fix.append(finding)
        elif is_unverified(finding):
            unverified.append(finding)
        elif finding.severity is Severity.STRUCTURE:
            should_fix.append(finding)
        elif finding.severity is Severity.STYLE or _has_copy_edit(finding):
            polish.append(finding)
    return Report(
        document_id=document.id,
        profile=profile,
        verdict_line=verdict_line(ranked, partial=partial),
        counts=count_by_severity(ranked),
        must_fix=must_fix,
        unverified=unverified,
        counter_case=counter_case(ledger),
        should_fix=should_fix,
        polish=polish,
        originality=originality,
        ledger=ledger,
        usage=usage,
        notes=list(dict.fromkeys(notes)),
    )
