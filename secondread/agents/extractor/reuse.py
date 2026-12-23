"""Reuse claims sentence by sentence when a draft is reviewed again (issue #54).

Which claims the extractor pulls out varies between runs, and that is the main
source of differences between two reviews of one draft. The whole-draft cache
(``cache.py``) only helps when the text is identical; in a normal edit loop a
few sentences change each time. This module keeps each claim with the sentence
it was quoted from, so the next review re-extracts only what changed:

- After a successful extraction, every sentence's claims are stored under a
  hash of the sentence, with offsets relative to the sentence and a hash of its
  paragraph. A sentence with no claims is stored too.
- On the next review, a sentence whose hash is stored reuses its claims if
  either its paragraph is unchanged, or every stored claim is
  **self-contained**: its standalone restatement adds no name or number that
  the sentence itself lacks. A claim whose restatement resolved a pronoun or
  reference from another sentence ("they" -> "Spain") is **contextual**. It
  is reused while its whole paragraph is unchanged, or else when every name
  and number it borrowed still appears in the unchanged sentences just before
  it in the paragraph: the run of earlier sentences that are the same, in the
  same order, as when it was stored, with no edited, new or deleted sentence
  in between. Rename the subject, or insert a sentence between the subject and
  the pronoun, and it is re-extracted; edit a sentence after it, and it is
  reused. A sentence stored with no claims is reused only while its paragraph
  is unchanged.
- Every other sentence is re-extracted, with the full draft as context.

Only claims are reused: search, fetching and verdicts always run fresh.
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

REUSE_VERSION = "2"
"""Bump when extraction or segmentation changes, so older entries are ignored."""

_PARAGRAPH_RE = re.compile(r"\n[ \t]*\n")
_SENTENCE_END_RE = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s)|\n")
_TERM_RE = re.compile(r"[A-Za-z0-9][\w'’-]*")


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


def _terms(text: str) -> set[str]:
    return {t.casefold() for t in _TERM_RE.findall(text)}


def borrowed_terms(standalone: str, sentence_text: str) -> set[str]:
    """The names and numbers (capitalized words, words with a digit) in
    ``standalone`` that the sentence itself lacks, casefolded."""
    own = _terms(sentence_text)
    return {
        term.casefold()
        for term in _TERM_RE.findall(standalone)
        if (term[0].isupper() or any(ch.isdigit() for ch in term)) and term.casefold() not in own
    }


def is_contextual(standalone: str, sentence_text: str) -> bool:
    """True if ``standalone`` names something (a capitalized word or a number) the
    sentence itself does not: the restatement drew on another sentence."""
    return bool(borrowed_terms(standalone, sentence_text))


def _earlier_in_paragraph(sentences: Sequence[Sentence], index: int) -> list[Sentence]:
    """The sentences before ``sentences[index]`` in its paragraph, in order."""
    here = sentences[index]
    return [s for s in sentences[:index] if s.paragraph == here.paragraph]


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
    contextual: bool = False


class SentenceEntry(BaseModel):
    """What one sentence produced, the last time it was extracted."""

    model_config = ConfigDict(extra="forbid")

    version: str = REUSE_VERSION
    paragraph: str
    before: list[str] = Field(default_factory=list)
    """Keys of the sentences before this one in its paragraph, in order."""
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


def _unchanged_run(entry: SentenceEntry, earlier: Sequence[Sentence]) -> list[Sentence]:
    """The sentences just before this one that match, in order, the ones stored
    before it: from the nearest back to the first edited, new or deleted one."""
    run: list[Sentence] = []
    stored = entry.before
    for offset in range(1, min(len(earlier), len(stored)) + 1):
        if earlier[-offset].key != stored[-offset]:
            break
        run.append(earlier[-offset])
    return run


def _sources_hold(
    entry: SentenceEntry, sentence: Sentence, earlier: Sequence[Sentence], text: str
) -> bool:
    """True if every name or number the contextual claims borrowed still appears
    in the unchanged run of sentences just before ``sentence``."""
    sentence_text = sentence.span.text_of(text)
    needed: set[str] = set()
    for c in entry.claims:
        if c.contextual:
            needed |= borrowed_terms(c.standalone, sentence_text)
    if not needed:
        return True
    available: set[str] = set()
    for s in _unchanged_run(entry, earlier):
        available |= _terms(s.span.text_of(text))
    return needed <= available


def _reusable(
    entry: SentenceEntry, sentence: Sentence, text: str, earlier: Sequence[Sentence] = ()
) -> list[ReusedClaim] | None:
    """The entry's claims placed in ``text``, or None if they may not be reused.

    ``earlier`` is the sentences before ``sentence`` in its paragraph now.
    """
    if entry.paragraph != sentence.paragraph_key:
        if not entry.claims:
            return None
        if any(c.contextual for c in entry.claims) and not _sources_hold(
            entry, sentence, earlier, text
        ):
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
        for i, sentence in enumerate(plan.sentences):
            entry = self._load(sentence.key)
            placed = (
                _reusable(entry, sentence, text, _earlier_in_paragraph(plan.sentences, i))
                if entry is not None
                else None
            )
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
        by_sentence: dict[Span, list[StoredClaim]] = {s.span: [] for s in sentences}
        spanning: set[Span] = set()
        for claim in claims:
            home = next((s for s in sentences if s.contains(claim.span)), None)
            if home is None:
                spanning.update(s.span for s in sentences if s.span.overlaps(claim.span))
                continue
            sentence_text = home.span.text_of(text)
            by_sentence[home.span].append(
                StoredClaim(
                    start=claim.span.start - home.span.start,
                    end=claim.span.end - home.span.start,
                    type=claim.type,
                    importance=claim.importance,
                    standalone=claim.standalone,
                    contextual=is_contextual(claim.standalone, sentence_text),
                )
            )
        written = 0
        stamp = utcnow().isoformat()
        for i, sentence in enumerate(sentences):
            if sentence.span in spanning:
                continue
            entry = SentenceEntry(
                paragraph=sentence.paragraph_key,
                before=[s.key for s in _earlier_in_paragraph(sentences, i)],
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
