"""Text of a PDF, with sentences put back together.

A PDF stores positioned glyphs, not paragraphs. pdfminer groups them into lines
and boxes; this module then

- drops running headers, footers and page numbers;
- joins the lines of a paragraph, also across a column or page break;
- repairs words hyphenated at line ends;
- marks lines set clearly larger than the body text as Markdown headings.

Scanned pages hold pictures of text. There is no OCR, so a PDF that is mostly
scanned is refused instead of being reviewed in part.
"""

from __future__ import annotations

import io
import logging
import re
from collections import Counter
from dataclasses import dataclass
from statistics import median_low

from pdfminer.high_level import extract_pages
from pdfminer.layout import LAParams, LTChar, LTPage, LTTextBox, LTTextLine
from pdfminer.pdfdocument import PDFDocument, PDFPasswordIncorrect
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfparser import PDFParser

from secondread.documents.errors import UnreadableDocument

MAX_PAGES = 300
HEADING_RATIO = 1.15
"""A line at least this much larger than the body text is a heading."""
MAX_HEADING_WORDS = 20
HYPHENATED_SHARE = 0.03
"""Above this share of lines ending in a hyphen, the typesetter broke the words."""
MARGIN = 0.12
"""Top and bottom share of a page where running headers and footers sit."""

_SPACES = re.compile(r"\s+")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\ufffe\uffff]|\(cid:\d+\)")
_PAGE_NUMBER = re.compile(r"(?:page\s*)?[-–—]?\s*\d{1,4}\s*[-–—]?(?:\s*(?:/|of)\s*\d{1,4})?", re.I)
_BULLET = re.compile(r"[•◦▪‣●○■·–]\s+|[-*]\s+")
_ITEM = re.compile(r"[•◦▪‣●○■·]\s*|[-–*]\s+|\(?(?:\d{1,2}|[a-z])[.)]\s+")
_SENTENCE_END = re.compile(r"[.!?:;…][\"'”’)\]]*$")
_BROKEN_WORD = re.compile(r"(\w+)[-‐\xad]$")
_FIRST_WORD = re.compile(r"\w+")
_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"})


@dataclass(frozen=True)
class _Line:
    text: str
    size: float
    x0: float
    x1: float
    in_margin: bool


@dataclass
class _Paragraph:
    lines: list[str]
    size: float

    @property
    def is_item(self) -> bool:
        return bool(_ITEM.match(self.lines[0]))


def _clean(text: str) -> str:
    return _SPACES.sub(" ", _CONTROL.sub("", text).translate(_LIGATURES)).strip()


def _lines(box: LTTextBox, page: LTPage) -> list[_Line]:
    found = []
    for line in box:
        if not isinstance(line, LTTextLine):
            continue
        sizes = [c.size for c in line if isinstance(c, LTChar) and c.get_text().strip()]
        text = _clean(line.get_text())
        if text and sizes:
            low, high = page.y0 + MARGIN * page.height, page.y1 - MARGIN * page.height
            in_margin = line.y1 < low or line.y0 > high
            found.append(_Line(text, median_low(sizes), line.x0, line.x1, in_margin))
    return found


def _count_pages(data: bytes) -> int:
    document = PDFDocument(PDFParser(io.BytesIO(data)))
    count = 0
    for _ in PDFPage.create_pages(document):
        count += 1
        if count > MAX_PAGES:
            raise UnreadableDocument(f"the PDF has more than {MAX_PAGES} pages")
    return count


def _read_pages(data: bytes) -> list[list[list[_Line]]]:
    """Pages of boxes of lines, in reading order."""
    logging.getLogger("pdfminer").setLevel(logging.ERROR)  # its warnings can quote the file
    pages = []
    for page in extract_pages(io.BytesIO(data), laparams=LAParams()):
        boxes = [_lines(box, page) for box in page if isinstance(box, LTTextBox)]
        pages.append([box for box in boxes if box])
    return pages


def _running_key(text: str) -> str:
    """The same for "Draft, page 3" and "Draft, page 4"."""
    return re.sub(r"\d+", "#", text).lower()


def _drop_running_lines(pages: list[list[list[_Line]]]) -> list[list[list[_Line]]]:
    seen: Counter[str] = Counter()
    for page in pages:
        seen.update({_running_key(ln.text) for box in page for ln in box if ln.in_margin})
    repeated = {k for k, n in seen.items() if n >= 3 or (n == 2 and len(pages) == 2)}

    def keep(line: _Line) -> bool:
        return not line.in_margin or (
            _running_key(line.text) not in repeated and not _PAGE_NUMBER.fullmatch(line.text)
        )

    return [
        [kept for box in page if (kept := [line for line in box if keep(line)])] for page in pages
    ]


def _split_box(box: list[_Line]) -> list[_Paragraph]:
    """Split a box where the size changes, an item starts or a paragraph ends."""
    left, right = min(ln.x0 for ln in box), max(ln.x1 for ln in box)
    paragraphs: list[_Paragraph] = []
    previous: _Line | None = None
    for line in box:
        starts = (
            previous is None
            or abs(line.size - previous.size) > 0.08 * max(line.size, previous.size)
            or bool(_ITEM.match(line.text))
            or (
                bool(_SENTENCE_END.search(previous.text))
                and (
                    previous.x1 < right - 0.15 * (right - left)  # a short last line
                    or (line.x0 > left + line.size and previous.x0 <= left + 1)  # an indent
                )
            )
        )
        if starts:
            paragraphs.append(_Paragraph([line.text], line.size))
        else:
            paragraphs[-1].lines.append(line.text)
        previous = line
    return paragraphs


def _continues(before: _Paragraph, after: _Paragraph) -> bool:
    """Whether ``after`` is the rest of a sentence cut by a column or page break."""
    return (
        abs(before.size - after.size) <= 0.08 * before.size
        and not after.is_item
        and not _SENTENCE_END.search(before.lines[-1])
        and after.lines[0][0].islower()
    )


def _join_lines(lines: list[str], vocabulary: set[str], *, hyphenated: bool) -> str:
    text = lines[0]
    for line in lines[1:]:
        broken, first = _BROKEN_WORD.search(text), _FIRST_WORD.match(line)
        if broken and first and first.group(0)[0].islower():
            head, tail = broken.group(1), first.group(0)
            whole = f"{head}{tail}".lower() in vocabulary
            compound = (
                f"{head}-{tail}".lower() in vocabulary
                or text[: broken.start()].endswith("-")  # "stop-the-" + "world"
                or (len(head) > 2 and {head.lower(), tail.lower()} <= vocabulary)
            )
            if text.endswith("\xad") or whole or (hyphenated and not compound):
                text = text[:-1]
            text += line
        else:
            text += f" {line}"
    return text


def _vocabulary(paragraphs: list[_Paragraph]) -> set[str]:
    """The words of the document, without the halves of words broken at line ends."""
    words: set[str] = set()
    for paragraph in paragraphs:
        after_break = False
        for line in paragraph.lines:
            whole = _FIRST_WORD.sub("", line, count=1) if after_break else line
            after_break = bool(_BROKEN_WORD.search(line))
            words.update(re.findall(r"\w+(?:-\w+)*", _BROKEN_WORD.sub("", whole).lower()))
    return words


def _render(paragraphs: list[_Paragraph]) -> str:
    lines = [line for p in paragraphs for line in p.lines]
    vocabulary = _vocabulary(paragraphs)
    hyphens = sum(1 for ln in lines if _BROKEN_WORD.search(ln))
    hyphenated = hyphens > 2 and hyphens > HYPHENATED_SHARE * len(lines)

    weights: Counter[float] = Counter()
    for paragraph in paragraphs:
        weights[round(paragraph.size, 1)] += sum(len(line) for line in paragraph.lines)
    body = weights.most_common(1)[0][0]

    out: list[str] = []
    was_item = False
    for paragraph in paragraphs:
        text = _join_lines(paragraph.lines, vocabulary, hyphenated=hyphenated)
        is_heading = (
            paragraph.size >= HEADING_RATIO * body
            and len(text.split()) <= MAX_HEADING_WORDS
            and any(c.isalpha() for c in text)
        )
        is_item = paragraph.is_item and not is_heading
        if is_heading:
            text = f"{'#' if paragraph.size >= 1.6 * body else '##'} {text}"
        elif is_item:
            text = _BULLET.sub("- ", text, count=1)
        if out:
            out.append("\n" if is_item and was_item else "\n\n")
        out.append(text)
        was_item = is_item
    return "".join(out)


def pdf_text(data: bytes) -> str:
    """The text of a PDF. Raises ``UnreadableDocument``."""
    try:
        _count_pages(data)
        pages = _read_pages(data)
    except UnreadableDocument:
        raise
    except PDFPasswordIncorrect:
        raise UnreadableDocument(
            "the PDF is password-protected; save a copy without a password"
        ) from None
    except Exception:  # pdfminer raises many types on damaged files
        raise UnreadableDocument("the PDF is damaged or is not a PDF file") from None

    without_text = sum(1 for page in pages if not page)
    if not pages or without_text * 2 > len(pages):
        raise UnreadableDocument(
            "the PDF has no text on most pages: it looks scanned, and scans are not read. "
            "Run text recognition (OCR) on it first"
        )
    paragraphs: list[_Paragraph] = []
    for page in _drop_running_lines(pages):
        for box in page:
            for paragraph in _split_box(box):
                if paragraphs and _continues(paragraphs[-1], paragraph):
                    paragraphs[-1].lines.extend(paragraph.lines)
                else:
                    paragraphs.append(paragraph)
    return _render(paragraphs) if paragraphs else ""
