"""Reuse claims sentence by sentence when a draft is reviewed again (issue #54).

Which claims the extractor pulls out varies between runs, and that is the main
source of differences between two reviews of one draft. The whole-draft cache
(``cache.py``) only helps when the text is identical; in a normal edit loop a
few sentences change each time. This module keeps each claim with the sentence
it was quoted from, so the next review re-extracts only what changed:

- After a successful extraction, every sentence's claims are stored under a
  hash of the sentence, with offsets relative to the sentence. A sentence with
  no claims is stored too, and reused only while its paragraph is unchanged.
- On the next review, a sentence whose hash is stored reuses its claims if
  what they lean on is unchanged too. A claim is **self-contained** if its
  standalone restatement takes nothing from another sentence. Otherwise ("He
  won 5" restated as "Messi won 5") it leans on the text from the nearest
  earlier sentence that supplies what it borrowed, in any paragraph, up to the
  claim. Rename the subject there, or edit, insert or delete a sentence in
  between, and the claim is re-extracted; edit anything above or after, and it
  is reused. If the source cannot be found, it leans on everything before it
  (see ``leans_from``).
- Every other sentence is re-extracted, with the full draft as context.

The fact-checker and devil's advocate use the same rule (``claim_context``) to
decide whether a claim still means what it did.
Entries live in one file per sentence hash, written atomically with owner-only
permissions (directory 0700, files 0600). A file that does not parse, or was
written by another ``REUSE_VERSION``, is ignored. Claims that span more than
one sentence are not stored; their sentences are re-extracted.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from secondread.agents.extractor.lines import closing_breaks
from secondread.contracts.models import Claim, ClaimType, Span, utcnow

log = logging.getLogger(__name__)

REUSE_VERSION = "3"
"""Bump when extraction or segmentation changes, so older entries are ignored."""

_PARAGRAPH_RE = re.compile(r"\n[ \t]*\n")
_SENTENCE_END_RE = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s)|\n")
_TERM_RE = re.compile(r"[A-Za-z0-9][\w'’-]*")
_POSSESSIVE_RE = re.compile(r"['’]s?$")
_REFERS_BACK_RE = re.compile(
    r"\b(?:it|its|they|them|their|theirs|he|him|his|she|her|hers|this|that|these|those|"
    r"former|latter|same|such|there|then)\b",
    re.IGNORECASE,
)
_UNRESOLVED_RE = re.compile(
    r"\W*(?:it|its|they|their|he|his|she|her|this|that|these|those)\b", re.IGNORECASE
)
"""A restatement that still opens with a pronoun."""
_MIN_WORD_CHARS = 4
"""Shorter lowercase words ("the", "won") say nothing about what a claim refers to."""
DOCUMENT_START = "^"
"""Stands for the start of the document in ``StoredClaim.leans_on``."""


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def _norm(text: str) -> str:
    return " ".join(text.split())


def _digest(text: str) -> str:
    h = hashlib.sha256()
    h.update(REUSE_VERSION.encode("utf-8") + b"\0" + _norm(text).encode("utf-8"))
    return h.hexdigest()


@dataclass(frozen=True)
class Sentence:
    """One sentence of a document: ``span`` within ``paragraph``, both into the text."""

    span: Span
    paragraph: Span
    key: str
    """Hash of the sentence text (whitespace-normalized)."""
    paragraph_key: str
    """Hash of the paragraph text (whitespace-normalized)."""

    def contains(self, span: Span) -> bool:
        return self.span.contains(span)


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _paragraphs(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = 0
    for match in _PARAGRAPH_RE.finditer(text):
        out.append((start, match.start()))
        start = match.end()
    out.append((start, len(text)))
    return [p for p in (_trimmed(text, s, e) for s, e in out) if p[1] > p[0]]


def segment(text: str) -> list[Sentence]:
    """Split ``text`` into sentences, in order. Paragraphs are separated by a blank line.

    A sentence ends at ``.``, ``!`` or ``?`` (plus closing quotes or brackets)
    followed by whitespace, or at a line break that ends a block (so headings and
    list items are sentences of their own, and a hard-wrapped sentence stays
    whole; see ``lines``). Abbreviations may split a sentence in two; that
    only means its claims are stored in two parts or re-extracted.
    """
    sentences: list[Sentence] = []
    closing = closing_breaks(text)
    for p_start, p_end in _paragraphs(text):
        paragraph = Span(start=p_start, end=p_end)
        p_key = _digest(text[p_start:p_end])
        cut = p_start
        bounds: list[tuple[int, int]] = []
        for match in _SENTENCE_END_RE.finditer(text, p_start, p_end):
            if match.group() == "\n" and match.start() not in closing:
                continue
            bounds.append((cut, match.end()))
            cut = match.end()
        bounds.append((cut, p_end))
        for s, e in bounds:
            s, e = _trimmed(text, s, e)
            if e > s:
                sentences.append(
                    Sentence(
                        span=Span(start=s, end=e),
                        paragraph=paragraph,
                        key=_digest(text[s:e]),
                        paragraph_key=p_key,
                    )
                )
    return sentences


def _term(word: str) -> str:
    return _POSSESSIVE_RE.sub("", word).casefold()


def _terms(text: str) -> set[str]:
    return {_term(t) for t in _TERM_RE.findall(text)}


def borrowed_terms(standalone: str, sentence_text: str) -> set[str]:
    """The names and numbers (capitalized words, words with a digit) in
    ``standalone`` that the sentence itself lacks, casefolded."""
    own = _terms(sentence_text)
    return {
        _term(term)
        for term in _TERM_RE.findall(standalone)
        if (term[0].isupper() or any(ch.isdigit() for ch in term)) and _term(term) not in own
    }


def leans_from(
    text: str, sentences: Sequence[Sentence], index: int, own: str, standalone: str
) -> int | None:
    """Where the text a claim leans on starts, for a claim in ``sentences[index]``.

    ``own`` is the text of the claim's sentence. Returns ``index`` for a
    self-contained claim, an earlier index when the sentences from there on
    supply everything its restatement borrowed, and None when it leans on
    something that cannot be traced: then everything before it counts.
    """
    if not standalone.strip():
        return None if _REFERS_BACK_RE.search(own) else index
    if _UNRESOLVED_RE.match(standalone):
        return None
    names = borrowed_terms(standalone, own)
    # Common nouns can be borrowed too ("it" -> "the bridge"). One that appears
    # nowhere earlier is the extractor's own wording, not a reference.
    earlier = _terms(text[: sentences[index].span.start])
    words = {t for t in _terms(standalone) - _terms(own) if len(t) >= _MIN_WORD_CHARS}
    needed = names | (words & earlier)
    start = index
    while needed and start > 0:
        start -= 1
        needed -= _terms(sentences[start].span.text_of(text))
    return None if needed else start


def claim_context(text: str, claim: Claim) -> str:
    """The part of ``text`` that gives ``claim`` its meaning: its own sentence,
    from the sentence it leans on (see ``leans_from``). If this text and the
    claim are unchanged, so is what the claim says."""
    sentences = segment(text)
    home = [i for i, s in enumerate(sentences) if s.span.overlaps(claim.span)]
    if not home:
        return _norm(text)
    end = sentences[home[-1]].span.end
    own = text[sentences[home[0]].span.start : end]
    start = leans_from(text, sentences, home[0], own, claim.standalone)
    return _norm(text[0 if start is None else sentences[start].span.start : end])


# ---------------------------------------------------------------------------
# Stored entries
# ---------------------------------------------------------------------------


class StoredClaim(BaseModel):
    """A claim relative to its sentence."""

    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    type: ClaimType
    importance: float = Field(ge=0.0, le=1.0)
    standalone: str = ""
    leans_on: list[str] = Field(default_factory=list)
    """Keys of the sentences the claim leans on, in order, up to the one just
    before it; led by ``DOCUMENT_START`` if it leans on everything before it."""


class SentenceEntry(BaseModel):
    """What one sentence produced, the last time it was extracted."""

    model_config = ConfigDict(extra="forbid")

    version: str = REUSE_VERSION
    paragraph: str
    claims: list[StoredClaim] = Field(default_factory=list)
    saved_at: str = ""


@dataclass(frozen=True)
class ReusedClaim:
    """A stored claim placed in the current document."""

    span: Span
    type: ClaimType
    importance: float
    standalone: str


@dataclass
class ReusePlan:
    """For one document: claims to reuse and sentences to extract afresh."""

    sentences: list[Sentence]
    reused: list[ReusedClaim] = field(default_factory=list)
    fresh: list[Sentence] = field(default_factory=list)
    reused_sentences: int = 0

    @property
    def everything_fresh(self) -> bool:
        return not self.reused_sentences

    def fresh_only(self, span: Span) -> bool:
        """True if every sentence ``span`` touches is to be extracted afresh."""
        touched = [s for s in self.sentences if s.span.overlaps(span)]
        fresh = {s.span for s in self.fresh}
        return bool(touched) and all(s.span in fresh for s in touched)


def _reusable(
    entry: SentenceEntry, sentence: Sentence, earlier: Sequence[str]
) -> list[ReusedClaim] | None:
    """The entry's claims placed in ``text``, or None if they may not be reused.

    ``earlier`` is ``DOCUMENT_START`` and the keys of the sentences before
    ``sentence`` now.
    """
    if not entry.claims and entry.paragraph != sentence.paragraph_key:
        return None
    for c in entry.claims:
        if c.leans_on and list(earlier[-len(c.leans_on) :]) != c.leans_on:
            return None
    length = sentence.span.end - sentence.span.start
    placed: list[ReusedClaim] = []
    for c in entry.claims:
        if c.end > length or c.end <= c.start:
            return None  # stale or corrupt: extract afresh
        start = sentence.span.start + c.start
        span = Span(start=start, end=sentence.span.start + c.end)
        placed.append(ReusedClaim(span, c.type, c.importance, c.standalone))
    return placed


class ClaimReuseStore:
    """Sentence-level claim store in ``directory`` (created on first save)."""

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory).expanduser()

    def __repr__(self) -> str:
        return f"ClaimReuseStore({str(self.directory)!r})"

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def _load(self, key: str) -> SentenceEntry | None:
        try:
            entry = SentenceEntry.model_validate_json(self._path(key).read_text("utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, ValidationError) as exc:
            log.info("claim reuse: ignoring unreadable entry (%s)", type(exc).__name__)
            return None
        return entry if entry.version == REUSE_VERSION else None

    def plan(self, text: str) -> ReusePlan:
        """Which claims of ``text`` can be reused and which sentences need extraction."""
        plan = ReusePlan(sentences=segment(text))
        keys = [DOCUMENT_START, *(s.key for s in plan.sentences)]
        for i, sentence in enumerate(plan.sentences):
            entry = self._load(sentence.key)
            placed = _reusable(entry, sentence, keys[: i + 1]) if entry is not None else None
            if placed is None:
                plan.fresh.append(sentence)
            else:
                plan.reused.extend(placed)
                plan.reused_sentences += 1
        return plan

    def save(self, text: str, sentences: Sequence[Sentence], claims: Iterable[Claim]) -> int:
        """Store each sentence's claims; returns how many sentences were written.

        A claim that does not lie inside a single sentence is not stored, and
        neither is any sentence it touches (it will be re-extracted next time).
        """
        keys = [DOCUMENT_START, *(s.key for s in sentences)]
        by_sentence: dict[Span, list[StoredClaim]] = {s.span: [] for s in sentences}
        spanning: set[Span] = set()
        for claim in claims:
            index = next((i for i, s in enumerate(sentences) if s.contains(claim.span)), None)
            if index is None:
                spanning.update(s.span for s in sentences if s.span.overlaps(claim.span))
                continue
            home = sentences[index]
            start = leans_from(text, sentences, index, home.span.text_of(text), claim.standalone)
            by_sentence[home.span].append(
                StoredClaim(
                    start=claim.span.start - home.span.start,
                    end=claim.span.end - home.span.start,
                    type=claim.type,
                    importance=claim.importance,
                    standalone=claim.standalone,
                    leans_on=keys[0 if start is None else start + 1 : index + 1],
                )
            )
        written = 0
        stamp = utcnow().isoformat()
        for sentence in sentences:
            if sentence.span in spanning:
                continue
            entry = SentenceEntry(
                paragraph=sentence.paragraph_key,
                claims=by_sentence[sentence.span],
                saved_at=stamp,
            )
            if self._write(sentence.key, entry):
                written += 1
        return written

    def _write(self, key: str, entry: SentenceEntry) -> bool:
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=".tmp-", suffix=".json")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(entry.model_dump_json())
                os.chmod(tmp, 0o600)
                os.replace(tmp, self._path(key))
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp)
        except OSError as exc:
            log.info("claim reuse: could not store an entry (%s)", type(exc).__name__)
            return False
        return True
