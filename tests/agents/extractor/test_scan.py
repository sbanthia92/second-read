"""The code scan that adds headings and venue sentences the model skipped."""

from __future__ import annotations

from secondread.agents.extractor import TAG_EXTRACT, ExtractorAgent
from secondread.agents.extractor.agent import MAX_SCANNED_CLAIMS
from secondread.agents.extractor.scan import heading_spans, venue_spans
from secondread.contracts import AddClaim, ClaimType, Document, Span
from secondread.testing.fakes import FakeLLM, make_context

ARTICLE = (
    "United plunge into crisis as Pochettino matches worst start since 1921\n\n"
    "Manchester United are staring into the abyss after another defeat at Old Trafford. "
    "The manager has endured a nightmare.\n\n"
    "POCHETTINO EQUALS 1980 DISASTER\n\n"
    "Pochettino lost his third consecutive league match on Wednesday.\n\n"
    "Q3 remote work survey\n\n"
    "RELEGATION FEARS ENGULF UNITED\n"
)


def _texts(spans: list[Span], text: str = ARTICLE) -> list[str]:
    return [text[s.start : s.end] for s in spans]


def test_headings_with_a_standalone_number_only() -> None:
    found = _texts(heading_spans(ARTICLE))
    assert "POCHETTINO EQUALS 1980 DISASTER" in found
    assert "United plunge into crisis as Pochettino matches worst start since 1921" in found
    assert "Q3 remote work survey" not in found  # "Q3" is not a number on its own
    assert "RELEGATION FEARS ENGULF UNITED" not in found  # no number
    # A sentence that ends with a full stop is not a heading.
    assert not any(t.endswith(".") for t in found)


def test_heading_must_stand_on_its_own_line() -> None:
    text = "Intro line\nScore was 3 nil\nmore text here."
    assert heading_spans(text) == []


def test_venue_sentences() -> None:
    found = _texts(venue_spans(ARTICLE))
    assert found == [
        "Manchester United are staring into the abyss after another defeat at Old Trafford."
    ]
    assert venue_spans("They met at noon. It rained at 3pm.") == []


def test_section_numbers_are_not_facts() -> None:
    assert heading_spans("### 9. Three model tiers\n\n2.1) Scope\n") == []
    assert _texts(heading_spans("3. THE 1980 DISASTER"), "3. THE 1980 DISASTER") == [
        "3. THE 1980 DISASTER"
    ]


WRAPPED = (
    "- CVE IDs and RFC numbers named in your claims are looked up at NVD and the\n  RFC Editor."
)


def test_a_wrapped_sentence_is_kept_whole() -> None:
    assert _texts(venue_spans(WRAPPED), WRAPPED) == [WRAPPED]


def test_lines_that_end_on_purpose_are_not_joined() -> None:
    lines = [
        "# A heading long enough to look like a wrapped line of a paragraph",
        "They won at Wembley in a match that nobody there has ever forgotten",
        "- a list item",
        "Venue: at Anfield",
        "Next line",
    ]
    text = "\n".join(lines)
    assert _texts(venue_spans(text), text) == [lines[1], lines[3]]


async def test_extractor_adds_skipped_heading_and_venue_as_factual_claims() -> None:
    doc = Document.from_text(ARTICLE)
    reply = {
        "claims": [
            {
                "quote": "Pochettino lost his third consecutive league match on Wednesday.",
                "standalone": "",
                "type": "factual",
                "importance": 0.7,
            }
        ]
    }
    ctx = make_context(doc, llm=FakeLLM({TAG_EXTRACT: reply}))
    result = await ExtractorAgent().run(ctx)
    claims = [u.claim for u in result.ledger_updates if isinstance(u, AddClaim)]
    texts = {c.text: c for c in claims}
    assert "POCHETTINO EQUALS 1980 DISASTER" in texts
    venue = "Manchester United are staring into the abyss after another defeat at Old Trafford."
    assert venue in texts
    assert texts[venue].type is ClaimType.FACTUAL
    # The model's own claim is kept once, not duplicated by the scan.
    model_claim = "Pochettino lost his third consecutive league match on Wednesday."
    assert sum(c.text == model_claim for c in claims) == 1
    for claim in claims:
        assert doc.text[claim.span.start : claim.span.end] == claim.text


async def test_scan_skips_text_the_model_already_covered_and_is_capped() -> None:
    headings = "\n\n".join(f"HEADING NUMBER {i}" for i in range(1, 20))
    doc = Document.from_text(headings + "\n\nThe end of the article came at Old Trafford.\n")
    reply = {
        "claims": [
            {"quote": "HEADING NUMBER 1", "standalone": "", "type": "factual", "importance": 0.9}
        ]
    }
    ctx = make_context(doc, llm=FakeLLM({TAG_EXTRACT: reply}))
    result = await ExtractorAgent().run(ctx)
    claims = [u.claim for u in result.ledger_updates if isinstance(u, AddClaim)]
    assert sum(c.text == "HEADING NUMBER 1" for c in claims) == 1
    assert len(claims) == 1 + MAX_SCANNED_CLAIMS
