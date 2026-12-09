"""Real-key check for sentence-level claim reuse (issue #54).

Reviews a short two-paragraph draft, edits two sentences, reviews it again with
the same claim store, and checks that every unchanged sentence whose claims were
reused comes back with identical claims (text, standalone, type, importance).
Unchanged sentences that were re-extracted because a claim depended on an
earlier sentence with an edit in between are listed, not failed. Searches
and verdicts run fresh both times.

Usage::

    uv run python -m scripts.check_claim_reuse [--json PATH]

Needs ``ANTHROPIC_API_KEY`` and ``TAVILY_API_KEY`` (environment or ``.env``).
Uses the product's default models. Costs roughly $0.30-0.60 in model tokens
plus up to 24 searches; the second review is skipped if the first costs more
than $0.50. Exit status: 0 pass, 1 fail, 2 missing keys or setup. Keys are
never printed. A markdown summary is printed, and appended to
``$GITHUB_STEP_SUMMARY`` when set.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from secondread.agents.extractor.reuse import ClaimReuseStore, borrowed_terms, segment
from secondread.cli.envfile import load_env_file, merge_env
from secondread.contracts import Budget, Document, Profile, ProgressEvent, Report
from secondread.pipeline import run_review
from secondread.registry import (
    CLAIM_REUSE_ENV,
    EXTRACTION_CACHE_ENV,
    REVIEW_CACHE_ENV,
    aclose_registry,
    build_registry_from_env,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
KEYS = ("ANTHROPIC_API_KEY", "TAVILY_API_KEY")

DRAFT = """\
The Channel Tunnel opened in 1994 and links Folkestone in England with \
Coquelles in France. It is about 50 kilometres long, with roughly 38 kilometres \
under the sea. Eurostar trains run through it at up to 160 kilometres per hour. \
Building it cost far more than the original estimate.

High-speed rail is the most sensible way to travel between London and Paris. \
The journey takes about two hours and twenty minutes from city centre to city \
centre. Flying looks faster on paper, but airport security and transfers erase \
the gap. Rail also produces a fraction of the carbon emissions per passenger.
"""

EDITS: tuple[tuple[str, str], ...] = (
    (
        "Eurostar trains run through it at up to 160 kilometres per hour.",
        "Eurostar trains run through it at up to 200 kilometres per hour.",
    ),
    (
        "The journey takes about two hours and twenty minutes",
        "The journey takes about two hours and fifteen minutes",
    ),
)

PROFILE = Profile.OPINION
BUDGET = Budget(max_tokens=300_000, max_search_calls=12, max_seconds=600.0)
MAX_FIRST_USD = 0.50
MAX_TOTAL_USD = 1.00


@dataclass
class ReviewCost:
    label: str
    model_usd: float
    priced: bool
    llm_calls: int
    search_calls: int
    fetch_calls: int
    extractor_message: str = ""


@dataclass
class SentenceLine:
    sentence: str
    status: str
    claims: int
    borrowed: list[str] = field(default_factory=list)
    """Names and numbers the first review's standalones took from elsewhere."""


@dataclass
class Outcome:
    costs: list[ReviewCost] = field(default_factory=list)
    reused_sentences: int = 0
    identical: int = 0
    differing: list[str] = field(default_factory=list)
    re_extracted_unchanged: int = 0
    sentences: list[SentenceLine] = field(default_factory=list)
    """Each unchanged sentence: reused or re-extracted, and what its claims borrowed."""
    passed: bool = False
    reason: str = ""

    @property
    def total_usd(self) -> float:
        return sum(c.model_usd for c in self.costs)


def apply_edits(text: str) -> str:
    for old, new in EDITS:
        if text.count(old) != 1:
            raise ValueError("an edit does not match the draft exactly once")
        text = text.replace(old, new)
    return text


def review_env(base: Mapping[str, str], store: Path) -> dict[str, str]:
    """``base`` with the whole-draft cache, review cache and fake mode off and claim
    reuse in ``store``."""
    env = {k: v for k, v in base.items() if k not in (EXTRACTION_CACHE_ENV, "SECONDREAD_FAKE")}
    env[CLAIM_REUSE_ENV] = str(store)
    env[REVIEW_CACHE_ENV] = "off"
    return env


async def review(text: str, env: Mapping[str, str], label: str) -> tuple[Report, ReviewCost]:
    messages: list[str] = []

    def on_progress(event: ProgressEvent) -> None:
        if event.message.startswith("Extracted "):
            messages.append(event.message)

    registry = build_registry_from_env(env)
    try:
        report = await run_review(
            Document.from_text(text), PROFILE, on_progress, registry=registry, budget=BUDGET
        )
    finally:
        await aclose_registry(registry)
    usage = report.usage
    cost = ReviewCost(
        label=label,
        model_usd=usage.known_cost_usd,
        priced=usage.priced,
        llm_calls=usage.llm_calls,
        search_calls=usage.search_calls,
        fetch_calls=usage.fetch_calls,
        extractor_message=messages[-1] if messages else "",
    )
    return report, cost


Signature = tuple[int, int, str, str, str, float]


def claims_by_sentence(text: str, report: Report) -> dict[str, list[Signature]]:
    """Each sentence's claims (offsets relative to the sentence), keyed by sentence text."""
    sentences = segment(text)
    out: dict[str, list[Signature]] = {s.span.text_of(text): [] for s in sentences}
    for entry in report.ledger.entries.values():
        claim = entry.claim
        home = next((s for s in sentences if s.contains(claim.span)), None)
        if home is None:
            continue
        start = claim.span.start - home.span.start
        out[home.span.text_of(text)].append(
            (
                start,
                start + len(claim.text),
                claim.text,
                claim.standalone,
                claim.type.value,
                round(claim.importance, 4),
            )
        )
    return {k: sorted(v) for k, v in out.items()}


async def check(base: Mapping[str, str]) -> Outcome:
    outcome = Outcome()
    edited = apply_edits(DRAFT)
    with tempfile.TemporaryDirectory(prefix="claim-reuse-") as tmp:
        store_dir = Path(tmp) / "claims"
        env = review_env(base, store_dir)
        first, cost1 = await review(DRAFT, env, "first review")
        outcome.costs.append(cost1)
        if cost1.model_usd > MAX_FIRST_USD:
            outcome.reason = (
                f"first review cost ${cost1.model_usd:.3f}, over the ${MAX_FIRST_USD:.2f} "
                "limit; second review skipped"
            )
            return outcome

        plan = ClaimReuseStore(store_dir).plan(edited)
        fresh = set(plan.fresh)
        reused_keys = {s.span.text_of(edited) for s in plan.sentences if s not in fresh}
        second, cost2 = await review(edited, env, "second review")
        outcome.costs.append(cost2)

    before = claims_by_sentence(DRAFT, first)
    after = claims_by_sentence(edited, second)
    unchanged = [s for s in after if s in before]
    for sentence in unchanged:
        borrowed: set[str] = set()
        for sig in before[sentence]:
            borrowed |= borrowed_terms(sig[3], sentence)
        outcome.sentences.append(
            SentenceLine(
                sentence=sentence,
                status="reused" if sentence in reused_keys else "re-extracted",
                claims=len(before[sentence]),
                borrowed=sorted(borrowed),
            )
        )
        if sentence not in reused_keys:
            outcome.re_extracted_unchanged += 1
            continue
        outcome.reused_sentences += 1
        if before[sentence] == after[sentence]:
            outcome.identical += 1
        else:
            outcome.differing.append(sentence)

    if outcome.total_usd > MAX_TOTAL_USD:
        outcome.reason = f"total model cost ${outcome.total_usd:.3f} over ${MAX_TOTAL_USD:.2f}"
    elif outcome.reused_sentences == 0:
        outcome.reason = "no unchanged sentence was reused"
    elif outcome.differing:
        outcome.reason = f"{len(outcome.differing)} reused sentence(s) came back different"
    else:
        outcome.passed = True
        outcome.reason = "claims from every reused unchanged sentence are identical"
    return outcome


def markdown(outcome: Outcome) -> str:
    rows = [
        "### Claim reuse check (issue #54)",
        "",
        f"**{'PASS' if outcome.passed else 'FAIL'}**: {outcome.reason}.",
        "",
        f"- Unchanged sentences reused: {outcome.reused_sentences} ({outcome.identical} identical)",
        f"- Unchanged sentences re-extracted (depended on an earlier sentence, edit in between): "
        f"{outcome.re_extracted_unchanged}",
        f"- Model cost: **${outcome.total_usd:.3f}** "
        f"(searches: {sum(c.search_calls for c in outcome.costs)})",
        "",
        "| Review | Model $ | LLM | Search | Fetch | Extractor |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for c in outcome.costs:
        rows.append(
            f"| {c.label} | {c.model_usd:.3f}{'' if c.priced else '+'} | {c.llm_calls} "
            f"| {c.search_calls} | {c.fetch_calls} | {c.extractor_message} |"
        )
    if outcome.sentences:
        rows += [
            "",
            "| Unchanged sentence | Status | Claims | Borrowed terms |",
            "| --- | --- | --- | --- |",
        ]
        for line in outcome.sentences:
            rows.append(
                f"| {line.sentence} | {line.status} | {line.claims} "
                f"| {', '.join(line.borrowed) or '-'} |"
            )
    if outcome.differing:
        rows += ["", "Differing sentences:"]
        rows += [f"- {s}" for s in outcome.differing]
    return "\n".join(rows) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else "")
    parser.add_argument("--json", type=Path, default=None, help="also write the outcome here")
    args = parser.parse_args(argv)

    env_file = REPO_ROOT / ".env"
    base = merge_env(load_env_file(env_file) if env_file.is_file() else {}, os.environ)
    missing = [k for k in KEYS if not (base.get(k) or "").strip()]
    if missing:
        print(f"check_claim_reuse: needs {', '.join(missing)}", file=sys.stderr)
        return 2

    outcome = asyncio.run(check(base))
    text = markdown(outcome)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text)
    if args.json is not None:
        payload = {**asdict(outcome), "total_usd": outcome.total_usd}
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0 if outcome.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
