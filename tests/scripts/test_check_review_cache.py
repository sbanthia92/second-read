"""Offline test of the review-cache check script (#13): its comparison and summary."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from scripts import check_review_cache as script
from secondread.contracts import (
    AgentName,
    ClaimLedger,
    ClaimType,
    Document,
    Finding,
    Profile,
    Report,
    ResearchAction,
    ResearchStep,
    Severity,
    Verdict,
)
from secondread.providers.cache import CachedVerdict, DiskCache, VerdictCache
from secondread.registry import CLAIM_REUSE_ENV, EXTRACTION_CACHE_ENV, REVIEW_CACHE_ENV
from secondread.testing.fakes import claim_for

TEXT = "The bridge opened in 1932. It is 503 metres long. Its painters are famous."
CLAIMS = ("The bridge opened in 1932.", "It is 503 metres long.", "Its painters are famous.")
DOC = Document.from_text(TEXT, id="doc_bridge")


def _step(summary: str) -> ResearchStep:
    return ResearchStep(
        agent=AgentName.FACTCHECK,
        iteration=1,
        action=ResearchAction.STOP,
        input="x",
        summary=summary,
    )


def _report(verdicts: Mapping[str, tuple[Verdict, bool, bool]]) -> Report:
    """``verdicts``: claim -> (verdict, could not verify, reused from the cache)."""
    ledger = ClaimLedger()
    unverified: list[Finding] = []
    for index, (quote, (verdict, cnv, reused)) in enumerate(verdicts.items()):
        claim = claim_for(DOC, quote, ClaimType.FACTUAL, 0.6, id=f"c{index}")
        ledger.add_claim(claim)
        entry = ledger.get(claim.id)
        entry.verdict = verdict
        entry.research_trail = [_step(script.REUSED_MARK + " from ..." if reused else "done")]
        if cnv:
            unverified.append(
                Finding(
                    agent=AgentName.FACTCHECK,
                    severity=Severity.CONSIDER,
                    message="Could not confirm.",
                    claim_ids=[claim.id],
                )
            )
    return Report(
        document_id=DOC.id,
        profile=Profile.OPINION,
        verdict_line="",
        ledger=ledger,
        unverified=unverified,
    )


def _run(label: str, usd: float) -> script.ReviewRun:
    return script.ReviewRun(
        label=label,
        model_usd=usd,
        priced=True,
        llm_calls=3,
        search_budget=2,
        provider_searches=2,
        cached_searches=4,
        provider_fetches=1,
        cached_fetches=3,
        factcheck_tokens=0,
        factcheck_usd=0.0,
    )


def _fake(
    first: Report,
    second: Report,
    usd: tuple[float, float] = (0.5, 0.1),
    *,
    not_stored: frozenset[str] = frozenset(),
) -> tuple[list[str], object]:
    """A fake ``review``. The first review stores a verdict for every claim the
    report shows as checked and not "could not verify", except ``not_stored``."""
    calls: list[str] = []

    async def review(
        document: Document, profile: Profile, env: Mapping[str, str], label: str
    ) -> tuple[Report, script.ReviewRun]:
        calls.append(label)
        assert env[REVIEW_CACHE_ENV].endswith("review")
        assert (script.ADDED_SENTENCE in document.text) == (label == "one paragraph edited")
        if label == "first review":
            cache = VerdictCache(Path(env[REVIEW_CACHE_ENV]) / "verdicts")
            for text, (verdict, cnv, _) in script._verdicts(first).items():
                if verdict is not Verdict.UNCHECKED and not cnv and text not in not_stored:
                    cache.put(DiskCache.key_of(text), CachedVerdict(claim=text, verdict=verdict))
            return first, _run(label, usd[0])
        return second, _run(label, usd[1])

    return calls, review


@pytest.fixture(autouse=True)
def _smoke_doc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(script, "load_smoke_document", lambda: (DOC, Profile.OPINION))


KEYS = {"ANTHROPIC_API_KEY": "x", "TAVILY_API_KEY": "y"}


async def test_passes_when_stored_verdicts_are_reused(monkeypatch: pytest.MonkeyPatch):
    first = _report(
        {
            CLAIMS[0]: (Verdict.VERIFIED, False, False),
            CLAIMS[1]: (Verdict.WRONG, False, False),
            CLAIMS[2]: (Verdict.UNSUPPORTED, True, False),  # could not verify
        }
    )
    second = _report(
        {
            CLAIMS[0]: (Verdict.VERIFIED, False, True),
            CLAIMS[1]: (Verdict.WRONG, False, True),
            CLAIMS[2]: (Verdict.UNSUPPORTED, True, False),
        }
    )
    calls, review = _fake(first, second)
    monkeypatch.setattr(script, "review", review)
    outcome = await script.check(KEYS)
    assert outcome.passed, outcome.reason
    assert calls == ["first review", "second review", "one paragraph edited"]
    assert (outcome.stored, outcome.reused, outcome.rechecked_unverified) == (2, 2, 1)
    statuses = {line.claim: line.status for line in outcome.claims}
    assert statuses[CLAIMS[2]] == "re-checked (not stored: could not verify)"
    text = script.markdown(outcome)
    assert "**PASS**" in text and "Stored verdicts reused: 2 of 2" in text


async def test_a_merged_could_not_verify_claim_is_not_expected_back(
    monkeypatch: pytest.MonkeyPatch,
):
    # The report shows "unsupported" (the fact-checker's "could not verify" finding
    # merged under the devil's advocate's), but nothing was stored for it.
    first = _report(
        {
            CLAIMS[0]: (Verdict.VERIFIED, False, False),
            CLAIMS[1]: (Verdict.UNSUPPORTED, False, False),
        }
    )
    second = _report(
        {
            CLAIMS[0]: (Verdict.VERIFIED, False, True),
            CLAIMS[1]: (Verdict.UNSUPPORTED, False, False),
        }
    )
    _, review = _fake(first, second, not_stored=frozenset({CLAIMS[1]}))
    monkeypatch.setattr(script, "review", review)
    outcome = await script.check(KEYS)
    assert outcome.passed, outcome.reason
    assert (outcome.stored, outcome.reused, outcome.rechecked_unverified) == (1, 1, 1)
    statuses = {line.claim: line.status for line in outcome.claims}
    assert statuses[CLAIMS[1]] == "re-checked (not stored: could not verify)"


async def test_fails_when_a_stored_verdict_is_not_reused(monkeypatch: pytest.MonkeyPatch):
    first = _report({CLAIMS[0]: (Verdict.VERIFIED, False, False)})
    second = _report({CLAIMS[0]: (Verdict.VERIFIED, False, False)})
    monkeypatch.setattr(script, "review", _fake(first, second)[1])
    outcome = await script.check(KEYS)
    assert not outcome.passed
    assert outcome.not_reused == [CLAIMS[0]]


async def test_fails_when_a_reused_verdict_differs(monkeypatch: pytest.MonkeyPatch):
    first = _report({CLAIMS[0]: (Verdict.VERIFIED, False, False)})
    second = _report({CLAIMS[0]: (Verdict.WRONG, False, True)})
    monkeypatch.setattr(script, "review", _fake(first, second)[1])
    outcome = await script.check(KEYS)
    assert not outcome.passed
    assert outcome.mismatched == [CLAIMS[0]]


async def test_second_review_skipped_over_the_first_cost_cap(monkeypatch: pytest.MonkeyPatch):
    first = _report({CLAIMS[0]: (Verdict.VERIFIED, False, False)})
    calls, review = _fake(first, first, usd=(script.MAX_FIRST_USD + 0.01, 0.0))
    monkeypatch.setattr(script, "review", review)
    outcome = await script.check(KEYS)
    assert not outcome.passed
    assert calls == ["first review"]
    assert "later reviews skipped" in outcome.reason


async def test_fails_over_the_total_cost_cap(monkeypatch: pytest.MonkeyPatch):
    first = _report({CLAIMS[0]: (Verdict.VERIFIED, False, False)})
    second = _report({CLAIMS[0]: (Verdict.VERIFIED, False, True)})
    monkeypatch.setattr(script, "review", _fake(first, second, usd=(1.2, 0.9))[1])
    outcome = await script.check(KEYS)
    assert not outcome.passed
    assert "over $2.00" in outcome.reason


def test_review_env_uses_the_folder_and_drops_eval_settings(tmp_path: Path):
    base = {
        "ANTHROPIC_API_KEY": "x",
        EXTRACTION_CACHE_ENV: "/somewhere",
        "SECONDREAD_FAKE": "1",
        "SECONDREAD_SEARCH_CACHE_HOURS": "1",
        REVIEW_CACHE_ENV: "off",
    }
    env = script.review_env(base, tmp_path)
    assert env[REVIEW_CACHE_ENV] == str(tmp_path / "review")
    assert env[CLAIM_REUSE_ENV] == str(tmp_path / "claims")
    assert EXTRACTION_CACHE_ENV not in env and "SECONDREAD_FAKE" not in env
    assert "SECONDREAD_SEARCH_CACHE_HOURS" not in env


def test_missing_keys_exit_2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    for key in script.KEYS:
        monkeypatch.delenv(key, raising=False)
    assert script.main([]) == 2


async def test_review_runs_on_a_cached_registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from secondread.mcp_local.demo import demo_registry
    from secondread.providers.cache import CachingFetcher, CachingSearchClient
    from secondread.testing.fakes import FakeFetcher, FakeSearch

    def build(env: Mapping[str, str]) -> object:
        registry = demo_registry(delay=0.0)
        registry.search = CachingSearchClient(FakeSearch(), tmp_path / "s", provider="fake")
        registry.fetcher = CachingFetcher(FakeFetcher(), tmp_path / "p")
        return registry

    monkeypatch.setattr(script, "build_registry_from_env", build)
    report, run = await script.review(DOC, Profile.OPINION, {}, "first review")
    assert report.document_id == DOC.id
    assert run.label == "first review"
    assert (run.provider_searches, run.factcheck_provider_searches) == (0, 0)


async def test_review_refuses_a_registry_without_the_cache(monkeypatch: pytest.MonkeyPatch):
    from secondread.mcp_local.demo import demo_registry

    monkeypatch.setattr(script, "build_registry_from_env", lambda env: demo_registry(delay=0.0))
    with pytest.raises(RuntimeError, match="review cache is not on"):
        await script.review(DOC, Profile.OPINION, {}, "first review")
