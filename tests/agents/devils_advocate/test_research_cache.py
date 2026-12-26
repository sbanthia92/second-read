"""The review cache in the devil's advocate: unchanged claims keep their counter-evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from secondread.agents.devils_advocate import TAG_ASSESS, TAG_PLAN, TAG_REBUT, DevilsAdvocateAgent
from secondread.contracts import (
    AddRebuttal,
    AddResearchStep,
    AgentResult,
    ClaimLedger,
    ClaimType,
    Document,
    SearchResult,
)
from secondread.providers.cache import CachedResearch, ResultCache
from secondread.testing.fakes import FakeFetcher, FakeLLM, FakeSearch, claim_for, make_context
from tests.agents.devils_advocate.test_agent import (
    FATIGUE_PAGE,
    FATIGUE_QUOTE,
    FATIGUE_URL,
    _assess,
    _draft,
    _plan,
    _rebut,
)

CLAIM = "Pressing wins titles."
TEXT = f"{CLAIM} Everyone should do it."


def _cache(folder: Path) -> ResultCache[CachedResearch]:
    return ResultCache(folder, CachedResearch, label="counter")


async def _run(
    folder: Path,
    *,
    text: str = TEXT,
    quote: str = CLAIM,
    claim_id: str = "c1",
    readable: bool = True,
    found: bool = True,
    **kwargs: Any,
) -> tuple[AgentResult, FakeLLM, FakeSearch]:
    doc = Document.from_text(text)
    ledger = ClaimLedger()
    ledger.add_claim(claim_for(doc, quote, ClaimType.THESIS, 0.9, id=claim_id))
    evidence = [("S1", FATIGUE_QUOTE, True)] if found else []
    llm = FakeLLM(
        {
            TAG_PLAN: _plan("pressing fatigue"),
            TAG_ASSESS: _assess(*evidence),
            TAG_REBUT: _rebut(_draft([claim_id], evidence_ids=["E1"])),
        }
    )
    search = FakeSearch({"pressing": [SearchResult(url=FATIGUE_URL, title="Study")]})
    fetcher = FakeFetcher({FATIGUE_URL: FATIGUE_PAGE} if readable else {})
    ctx = make_context(doc, ledger=ledger, llm=llm, search=search, fetcher=fetcher, **kwargs)
    result = await DevilsAdvocateAgent(research_cache=_cache(folder)).run(ctx)
    return result, llm, search


def _tags(llm: FakeLLM) -> list[str]:
    return [c.tag for c in llm.calls]


def _cited(result: AgentResult) -> list[str]:
    return [
        e.excerpt
        for u in result.ledger_updates
        if isinstance(u, AddRebuttal)
        for e in u.rebuttal.evidence
    ]


async def test_an_unchanged_claim_reuses_its_evidence_and_only_the_case_is_rewritten(
    tmp_path: Path,
) -> None:
    first, llm, _ = await _run(tmp_path)
    assert _tags(llm) == [TAG_PLAN, TAG_ASSESS, TAG_REBUT]
    assert first.reused == 0

    # Another sentence changed, and the claim has a new ID.
    second, llm, search = await _run(
        tmp_path, text=f"{CLAIM} Some may disagree with me.", claim_id="c_new"
    )
    assert _tags(llm) == [TAG_REBUT]
    assert search.queries == []
    assert second.reused == 1
    assert _cited(second) == _cited(first) != []
    trail = [u for u in second.ledger_updates if isinstance(u, AddResearchStep)]
    assert {u.claim_id for u in trail} == {"c_new"}
    assert "Reused the counter-evidence" in trail[-1].step.summary


async def test_a_changed_claim_or_focus_is_researched_again(tmp_path: Path) -> None:
    await _run(tmp_path)
    edited = "Pressing often wins titles."
    _, llm, _ = await _run(tmp_path, text=f"{edited} Everyone should do it.", quote=edited)
    assert TAG_PLAN in _tags(llm)
    _, llm, _ = await _run(tmp_path, focus="injuries")
    assert TAG_PLAN in _tags(llm)


async def test_finding_nothing_is_stored_unless_a_page_could_not_be_read(tmp_path: Path) -> None:
    await _run(tmp_path / "unread", found=False, readable=False)
    assert _cache(tmp_path / "unread").stored() == []

    await _run(tmp_path / "read", found=False)
    _, llm, _ = await _run(tmp_path / "read", found=False)
    assert _tags(llm) == [TAG_REBUT]
