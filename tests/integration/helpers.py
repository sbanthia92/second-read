"""Shared plumbing for the integration suite: keys, the cost log, cached reviews.

Keys come from the environment, or from the repository's ``.env`` (variables
already set win). They are passed to the code under test and never printed:
skip reasons and assertion messages name variables, never values.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from secondread.cli.envfile import load_env_file, merge_env
from secondread.contracts import (
    Budget,
    Document,
    Finding,
    LedgerEntry,
    Profile,
    ProgressEvent,
    Report,
    Span,
    Usage,
    Verdict,
)
from secondread.orchestrator import AgentRegistry
from secondread.pipeline import run_review
from secondread.registry import (
    CLAIM_REUSE_ENV,
    REVIEW_CACHE_ENV,
    aclose_registry,
    build_registry_from_env,
    resolve_env_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

ANTHROPIC_KEY = "ANTHROPIC_API_KEY"
TAVILY_KEY = "TAVILY_API_KEY"

STRONG_MODEL_ENV = "SECONDREAD_MODEL_STRONG"
IT_STRONG_MODEL = "claude-sonnet-5-5"
"""Model for the strong tier in this suite (extractor, copy edit) unless
``SECONDREAD_MODEL_STRONG`` is already set. The product default is Opus; one-line
fixtures do not need it, and Sonnet costs half as much per token."""

COST_FILE_ENV = "SECONDREAD_IT_COST_FILE"
"""Optional path: write the run's cost log there as JSON."""

DROPPED_VARS = ("SECONDREAD_EXTRACTION_CACHE", "SECONDREAD_FAKE")
"""Settings that would let a review skip real work; never inherited."""

BUDGET = Budget(max_tokens=200_000, max_search_calls=12, max_seconds=300.0)
"""Per-review cap: a one-line fixture needs a fraction of this."""


# ---------------------------------------------------------------------------
# Environment and keys
# ---------------------------------------------------------------------------


def base_env() -> dict[str, str]:
    """``os.environ`` over the repository's ``.env`` (if any)."""
    env_file = REPO_ROOT / ".env"
    values = load_env_file(env_file) if env_file.is_file() else {}
    return merge_env(values, os.environ)


def has(env: Mapping[str, str], name: str) -> bool:
    return bool((env.get(name) or "").strip())


def require(*names: str) -> dict[str, str]:
    """The base environment, or skip the test when any of ``names`` is unset."""
    env = base_env()
    missing = [n for n in names if not has(env, n)]
    if missing:
        pytest.skip(f"integration test needs {', '.join(missing)}")
    return env


def review_env(env: Mapping[str, str], **overrides: str | None) -> dict[str, str]:
    """The environment a review in this suite runs with.

    Drops caching and fake-mode settings, turns sentence-level claim reuse and
    the review cache off (each test extracts and researches afresh), pins the
    cheaper strong-tier model unless one is set, then applies ``overrides``
    (``None`` removes a variable).
    """
    out = {k: v for k, v in env.items() if k not in DROPPED_VARS}
    out[CLAIM_REUSE_ENV] = "off"
    out[REVIEW_CACHE_ENV] = "off"
    out.setdefault(STRONG_MODEL_ENV, IT_STRONG_MODEL)
    for name, value in overrides.items():
        if value is None:
            out.pop(name, None)
        else:
            out[name] = value
    return out


# ---------------------------------------------------------------------------
# Cost log
# ---------------------------------------------------------------------------


@dataclass
class CostEntry:
    label: str
    model_usd: float
    priced: bool
    llm_calls: int
    search_calls: int
    fetch_calls: int


@dataclass
class CostLog:
    """Every real review this run made, for the end-of-run summary."""

    entries: list[CostEntry] = field(default_factory=list)

    def record(self, label: str, usage: Usage) -> None:
        self.entries.append(
            CostEntry(
                label=label,
                model_usd=usage.known_cost_usd,
                priced=usage.priced,
                llm_calls=usage.llm_calls,
                search_calls=usage.search_calls,
                fetch_calls=usage.fetch_calls,
            )
        )

    @property
    def total_usd(self) -> float:
        return sum(e.model_usd for e in self.entries)

    @property
    def total_searches(self) -> int:
        return sum(e.search_calls for e in self.entries)

    def lines(self) -> list[str]:
        if not self.entries:
            return ["No real reviews ran (no keys, or every integration test was skipped)."]
        out = [
            f"{len(self.entries)} review(s): model cost ${self.total_usd:.3f}, "
            f"{self.total_searches} search call(s)"
        ]
        for e in self.entries:
            mark = "" if e.priced else " (lower bound: unpriced model)"
            out.append(
                f"  {e.label}: ${e.model_usd:.3f}{mark}, {e.llm_calls} LLM, "
                f"{e.search_calls} search, {e.fetch_calls} fetch"
            )
        return out

    def markdown(self) -> str:
        rows = [
            "### Integration suite API cost",
            "",
            f"Model cost **${self.total_usd:.3f}** over {len(self.entries)} review(s); "
            f"{self.total_searches} search call(s).",
        ]
        if self.entries:
            rows += [
                "",
                "| Review | Model $ | LLM | Search | Fetch |",
                "| --- | --- | --- | --- | --- |",
            ]
            rows += [
                f"| {e.label} | {e.model_usd:.3f}{'' if e.priced else '+'} | {e.llm_calls} "
                f"| {e.search_calls} | {e.fetch_calls} |"
                for e in self.entries
            ]
        return "\n".join(rows) + "\n"

    def to_json(self) -> str:
        return json.dumps(
            {
                "total_model_usd": round(self.total_usd, 4),
                "total_search_calls": self.total_searches,
                "reviews": [e.__dict__ for e in self.entries],
            },
            indent=2,
        )


COST = CostLog()


# ---------------------------------------------------------------------------
# Reviews
# ---------------------------------------------------------------------------


def ignore_progress(event: ProgressEvent) -> None:
    del event


_CACHE: dict[tuple[str, str, str, str], tuple[Document, Report]] = {}


async def review(
    text: str, profile: Profile, env: Mapping[str, str], *, label: str, cache: bool = True
) -> tuple[Document, Report]:
    """Run one real review of ``text``, cached for the run.

    Tests that check different things about the same review (fixture, profile,
    search provider and strong model) share one paid run. The cache key holds
    no key values, so a test that changes a key must pass ``cache=False``.
    """
    config = resolve_env_config(env)
    key = (text, profile.value, config.search_provider, env.get(STRONG_MODEL_ENV, ""))
    if cache and key in _CACHE:
        return _CACHE[key]
    registry: AgentRegistry = build_registry_from_env(env)
    doc = Document.from_text(text)
    try:
        report = await run_review(doc, profile, ignore_progress, registry=registry, budget=BUDGET)
    finally:
        await aclose_registry(registry)
    COST.record(label, report.usage)
    if cache:
        _CACHE[key] = (doc, report)
    return doc, report


# ---------------------------------------------------------------------------
# Report inspection (structure only, never wording)
# ---------------------------------------------------------------------------


def span_of(text: str, part: str) -> Span:
    start = text.index(part)
    return Span(start=start, end=start + len(part))


def entries_in(report: Report, doc: Document, sentence: str) -> list[LedgerEntry]:
    """Ledger entries whose claim overlaps ``sentence``."""
    return report.ledger.claims_overlapping(span_of(doc.text, sentence))


def all_findings(report: Report) -> list[Finding]:
    return [
        *report.must_fix,
        *report.unverified,
        *report.should_fix,
        *report.polish,
        *report.ledger.findings.values(),
    ]


def findings_in(findings: Iterable[Finding], doc: Document, sentence: str) -> list[Finding]:
    span = span_of(doc.text, sentence)
    return [f for f in findings if f.span is not None and f.span.overlaps(span)]


def verdicts(entries: Iterable[LedgerEntry]) -> set[Verdict]:
    return {e.verdict for e in entries}


def agents_failed(report: Report) -> list[str]:
    """Report notes that say an agent did not run."""
    return [n for n in report.notes if "unavailable" in n or "did not finish" in n]


def describe(report: Report) -> str:
    """A key-free summary for assertion messages."""
    entries = [
        f"{e.claim.type.value}:{e.verdict.value}:{len(e.verdict_evidence)} src"
        for e in report.ledger.entries.values()
    ]
    return (
        f"verdict_line={report.verdict_line!r} entries={entries} "
        f"must_fix={len(report.must_fix)} unverified={len(report.unverified)} "
        f"notes={report.notes}"
    )
