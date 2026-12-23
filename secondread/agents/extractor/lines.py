"""Tell a line that was wrapped from a line that ends on purpose.

Drafts are often hard-wrapped at 72 or 80 columns, so a line break inside a
paragraph usually does not end a sentence. It does after a heading, a table row,
a rule, a short line ("Owner: Ana") or a Markdown hard break, and before a list
item, a heading, a table row or a quoted line.
"""

from __future__ import annotations

import re
from itertools import pairwise

MIN_WRAPPED_CHARS = 40
"""A line shorter than this was ended on purpose, not wrapped."""

_ALONE = re.compile(r"\s*(?:$|#{1,6}\s|\||([-=~^*_+])\1{2,}\s*$|`{3}|~{3})")
"""Blank lines, headings, table rows, rules and code fences."""
_STARTS_BLOCK = re.compile(r"\s*(?:[-*+•]\s|\d{1,3}[.)]\s|>)")


def closing_breaks(text: str) -> frozenset[int]:
    """Offsets of the line breaks in ``text`` that end a sentence or block."""
    closing: set[int] = set()
    offset = 0
    for line, following in pairwise(text.split("\n")):
        offset += len(line)
        wrapped = (
            len(line.strip()) >= MIN_WRAPPED_CHARS
            and not line.endswith(("  ", "\\"))
            and not _ALONE.match(line)
            and not _ALONE.match(following)
            and not _STARTS_BLOCK.match(following)
        )
        if not wrapped:
            closing.add(offset)
        offset += 1
    return frozenset(closing)
