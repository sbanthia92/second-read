"""Find checkable text the model tends to skip, without a model.

The extraction prompt asks for headings that state a fact and for where events
happened, but the extractor model still leaves them out ("EQUALS 1980
DISASTER", "another humiliating defeat at Old Trafford"). These functions find
them in code so they are always fact-checked:

- ``heading_spans``: a short line on its own (blank lines around it, no
  closing full stop) that contains a standalone number ("1980", not "Q3", and
  not a section number: "9. Model tiers").
- ``venue_spans``: a sentence that places something "at" a capitalised name
  ("at Old Trafford", "at the Emirates Stadium").

The extractor adds them as factual claims when no extracted claim already
covers them.
"""

from __future__ import annotations

import re

from secondread.agents.extractor.lines import closing_breaks
from secondread.contracts import Span

HEADING_MAX_WORDS = 12
_NUMBER = re.compile(r"(?<!\w)\d[\d,.%]*(?!\w)")
_SECTION_NUMBER = re.compile(r"^\d{1,2}(?:\.\d{1,2})*[.)]\s+")
_VENUE = re.compile(r"(?<!^)\bat\s+(?:the\s+)?[A-Z][\w'’.-]*")
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"'”’)]*\s+(?=[A-Z\"'“‘(])")


def heading_spans(text: str) -> list[Span]:
    """Standalone short lines that contain a number."""
    out: list[Span] = []
    lines = text.split("\n")
    offset = 0
    for i, line in enumerate(lines):
        start = offset
        offset += len(line) + 1
        stripped = line.strip().lstrip("#").strip()
        if not stripped or not _NUMBER.search(_SECTION_NUMBER.sub("", stripped)):
            continue
        if stripped[-1] in ".!?,;:" or len(stripped.split()) > HEADING_MAX_WORDS:
            continue
        before_blank = i == 0 or not lines[i - 1].strip()
        after_blank = i == len(lines) - 1 or not lines[i + 1].strip()
        if not (before_blank and after_blank):
            continue
        lead = line.index(stripped)
        out.append(Span(start=start + lead, end=start + lead + len(stripped)))
    return out


def _sentences(text: str) -> list[Span]:
    out: list[Span] = []
    offset = 0
    for end in [*sorted(closing_breaks(text)), len(text)]:
        block = text[offset:end]
        start = 0
        for match in _SENTENCE_END.finditer(block):
            out.append(Span(start=offset + start, end=offset + match.start()))
            start = match.end()
        out.append(Span(start=offset + start, end=end))
        offset = end + 1
    return [s for s in out if text[s.start : s.end].strip()]


def venue_spans(text: str) -> list[Span]:
    """Sentences that say where something happened ("at Old Trafford")."""
    out: list[Span] = []
    for span in _sentences(text):
        sentence = text[span.start : span.end]
        if _VENUE.search(sentence):
            stripped = sentence.strip()
            lead = sentence.index(stripped)
            out.append(Span(start=span.start + lead, end=span.start + lead + len(stripped)))
    return out


def overlaps(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end
