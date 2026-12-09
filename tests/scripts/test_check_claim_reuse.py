"""Offline test of the claim-reuse check script, with the extractor on FakeLLM."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from scripts import check_claim_reuse as script
from secondread.agents.extractor import TAG_EXTRACT, ExtractorAgent
from secondread.agents.extractor.reuse import ClaimReuseStore, segment
from secondread.contracts import AddClaim, ClaimLedger, Document, Message, Report
from secondread.registry import CLAIM_REUSE_ENV
from secondread.testing.fakes import FakeLLM, make_context


def every_sentence(messages: list[Message], schema: Any) -> dict[str, Any]:
    """A model that returns each sentence of the document it is asked about as a claim."""
    user = messages[1].content
    if "<<<BEGIN SENTENCES " in user:
        body = user.split("<<<BEGIN SENTENCES ", 1)[1].split(">>>\n", 1)[1]
        body = body.split("\n<<<END SENTENCES ", 1)[0]
        wanted = [line.removeprefix("- ") for line in body.splitlines()]
    else:
        body = user.split(">>>\n", 1)[1].rsplit("\n<<<END DOCUMENT ", 1)[0]
        wanted = [s.span.text_of(body) for s in segment(body)]
    return {
        "claims": [
            {"quote": w, "standalone": standalone(w), "type": "factual", "importance": 0.6}
            for w in wanted
        ]
    }


def standalone(sentence: str) -> str:
    """Resolve "it" the way a model would: those claims depend on the first sentence."""
    if sentence.startswith("It "):
        return "The Channel Tunnel" + sentence[2:]
    if sentence.startswith("Building it "):
        return sentence.replace("Building it ", "Building the Channel Tunnel ", 1)
    return sentence


async def fake_review(
    text: str, env: Mapping[str, str], label: str
) -> tuple[Report, script.ReviewCost]:
    llm = FakeLLM({TAG_EXTRACT: every_sentence})
    doc = Document.from_text(text)
    agent = ExtractorAgent(reuse=ClaimReuseStore(env[CLAIM_REUSE_ENV]))
    result = await agent.run(make_context(doc, llm=llm))
    ledger = ClaimLedger()
    for update in result.ledger_updates:
        assert isinstance(update, AddClaim)
        ledger.add_claim(update.claim)
    report = Report(document_id=doc.id, profile=script.PROFILE, verdict_line="", ledger=ledger)
    if label == "second review" and DRIFT:
        for entry in ledger.entries.values():
            entry.claim = entry.claim.model_copy(update={"importance": 0.9})
    cost = script.ReviewCost(label, 0.01, True, len(llm.calls), 0, 0)
    return report, cost


DRIFT = False


async def test_check_passes_when_reused_claims_are_identical(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(script, "review", fake_review)
    outcome = await script.check({"ANTHROPIC_API_KEY": "x", "TAVILY_API_KEY": "y"})
    assert outcome.passed, outcome.reason
    # Six sentences are unchanged. "It is about 50 kilometres long" borrowed
    # "Channel Tunnel" from the unchanged sentence just before it, so it is
    # reused. "Building it cost..." has the edited sentence in between, so it is
    # re-extracted. The other four are self-contained and reused.
    assert (outcome.reused_sentences, outcome.identical) == (5, 5)
    assert outcome.re_extracted_unchanged == 1
    lines = {line.sentence.split()[0]: line for line in outcome.sentences}
    assert lines["It"].status == "reused" and lines["It"].borrowed == ["channel", "tunnel"]
    assert lines["Building"].status == "re-extracted"
    assert lines["Building"].borrowed == ["channel", "tunnel"]
    assert "| re-extracted |" in script.markdown(outcome)
    assert outcome.total_usd == pytest.approx(0.02)
    assert "PASS" in script.markdown(outcome)


async def test_check_fails_when_a_reused_claim_changes(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(script, "review", fake_review)
    monkeypatch.setattr(sys.modules[__name__], "DRIFT", True)
    outcome = await script.check({})
    assert not outcome.passed
    assert len(outcome.differing) == 5
    assert "FAIL" in script.markdown(outcome)


def test_edits_apply_once():
    edited = script.apply_edits(script.DRAFT)
    assert edited != script.DRAFT
    assert len(segment(edited)) == len(segment(script.DRAFT)) == 8


def test_missing_keys_exit_2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    for key in script.KEYS:
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    assert script.main([]) == 2
