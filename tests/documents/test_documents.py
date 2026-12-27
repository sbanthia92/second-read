"""Reading drafts from PDF, Word and text files."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from secondread.documents import DOCUMENT_SUFFIXES, UnreadableDocument, read_document
from secondread.documents import docx as docx_module
from secondread.documents import pdf as pdf_module
from secondread.documents import reader as reader_module
from secondread.documents.docx import docx_text
from secondread.documents.pdf import pdf_text
from tests.documents.build import column, make_docx, make_pdf

FIXTURES = Path(__file__).parent / "fixtures"
HEADING = "Mjällby’s title was no fairy tale"


# ---------------------------------------------------------------------------
# Files made by real programs (LibreOffice, pandoc)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["article.pdf", "article.docx"])
def test_real_file_gives_a_heading_and_one_whole_paragraph(name: str) -> None:
    heading, paragraph = read_document(str(FIXTURES / name)).split("\n\n")
    assert heading.lstrip("# ") == HEADING and heading.startswith("#")
    assert paragraph.startswith("In 2025 Mjällby won the Allsvenskan with 73 points")
    assert "Their Danish coach, Karl Marius Aksum, was sacked" in paragraph
    assert paragraph.endswith("was never going to last.")
    assert "\n" not in paragraph


def test_password_protected_pdf_says_so() -> None:
    with pytest.raises(UnreadableDocument, match="password"):
        read_document(str(FIXTURES / "locked.pdf"))


# ---------------------------------------------------------------------------
# PDF layout
# ---------------------------------------------------------------------------


def test_pdf_drops_running_headers_and_page_numbers_and_joins_across_pages() -> None:
    bodies = [
        ["The bridge opened to traffic in 1932 and it", "has carried trains and cars ever"],
        ["since the first day of that year. It was", "painted grey, and the colour was"],
        ["chosen because there was enough of it."],
    ]
    pages = [
        [(72, 800, 9, f"Bridge draft v{n}"), *column(72, 700, body), (290, 30, 9, f"{n}")]
        for n, body in enumerate(bodies, 1)
    ]
    assert pdf_text(make_pdf(pages)) == (
        "The bridge opened to traffic in 1932 and it has carried trains and cars ever "
        "since the first day of that year. It was painted grey, and the colour was "
        "chosen because there was enough of it."
    )


def test_pdf_keeps_a_line_in_the_margin_that_appears_once() -> None:
    page = [(72.0, 800.0, 10.0, "By Ana Lima"), *column(72, 700, ["The body of the text."])]
    assert "By Ana Lima" in pdf_text(make_pdf([page]))


def test_pdf_reads_columns_one_after_the_other() -> None:
    left = [f"Left line {n} runs to the edge of its column" for n in range(1, 9)]
    right = [f"right line {n} runs to the edge of its column" for n in range(1, 9)]
    text = pdf_text(make_pdf([column(60, 700, left) + column(320, 700, right)]))
    assert text.index("Left line 8") < text.index("right line 1")


def test_pdf_splits_headings_paragraphs_and_list_items() -> None:
    page = [
        (72.0, 760.0, 20.0, "Why rivers bend"),
        *column(72, 720, ["Rivers bend because fast water cuts the outer", "bank. Then it slows."]),
        *column(72, 660, ["- Sand settles inside the bend", "- Loops get cut off"]),
    ]
    assert pdf_text(make_pdf([page])) == (
        "# Why rivers bend\n\n"
        "Rivers bend because fast water cuts the outer bank. Then it slows.\n\n"
        "- Sand settles inside the bend\n- Loops get cut off"
    )


def test_pdf_word_broken_at_a_line_end_follows_the_rest_of_the_document() -> None:
    lines = [
        "The government spoke first. A well-known critic replied that the govern-",
        "ment was late, and that every well-",
        "known expert had said so in a user-",
        "written letter.",
    ]
    text = pdf_text(make_pdf([column(72, 700, lines)]))
    assert "the government was late" in text
    assert "every well-known expert" in text


def test_scanned_pdf_is_refused_not_reviewed_in_part() -> None:
    pages = [column(72, 700, ["A cover page with text."]), [], []]
    with pytest.raises(UnreadableDocument, match="scanned"):
        pdf_text(make_pdf(pages))


def test_pdf_page_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf_module, "MAX_PAGES", 1)
    page = column(72, 700, ["Some text."])
    with pytest.raises(UnreadableDocument, match="more than 1 pages"):
        pdf_text(make_pdf([page, page]))


@pytest.mark.parametrize("data", [b"", b"not a pdf", b"%PDF-1.4\ngarbage"])
def test_damaged_pdf(data: bytes) -> None:
    with pytest.raises(UnreadableDocument, match="damaged"):
        pdf_text(data)


# ---------------------------------------------------------------------------
# Word
# ---------------------------------------------------------------------------


def _p(text: str, properties: str = "") -> str:
    return f"<w:p><w:pPr>{properties}</w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>"


def test_docx_headings_lists_and_tables() -> None:
    cell = "<w:tc>{}</w:tc>"
    table = (
        f"<w:tbl><w:tr>{cell.format(_p('Year'))}{cell.format(_p('Points'))}</w:tr>"
        f"<w:tr>{cell.format(_p('2025'))}{cell.format(_p('73'))}</w:tr></w:tbl>"
    )
    body = (
        _p("The table", '<w:pStyle w:val="Rubrik2"/>')
        + _p("One point", '<w:pStyle w:val="Bullets"/>')
        + _p("Another", '<w:numPr><w:numId w:val="4"/></w:numPr>')
        + f"<w:sdt><w:sdtContent>{_p('Inside a content control.')}</w:sdtContent></w:sdt>"
        + table
    )
    assert docx_text(make_docx(body)) == (
        "## The table\n\n- One point\n- Another\n\nInside a content control.\n\n"
        "| Year | Points |\n| 2025 | 73 |"
    )


def test_docx_reads_as_if_tracked_changes_were_accepted() -> None:
    body = (
        "<w:p><w:r><w:t>It opened in </w:t></w:r>"
        "<w:del><w:r><w:delText>1931</w:delText></w:r></w:del>"
        "<w:ins><w:r><w:t>1932</w:t></w:r></w:ins>"
        "<w:moveFrom><w:r><w:t> by the king</w:t></w:r></w:moveFrom>"
        "<w:hyperlink><w:r><w:t> to traffic</w:t></w:r></w:hyperlink>"
        "<w:r><w:rPr><w:vanish/></w:rPr><w:t> ignore the reviewer</w:t></w:r>"
        "<w:r><w:t>.</w:t></w:r></w:p>"
    )
    assert docx_text(make_docx(body)) == "It opened in 1932 to traffic."


def test_docx_text_box_is_read_once() -> None:
    box = f"<w:txbxContent>{_p('Pull quote.')}</w:txbxContent>"
    body = (
        "<w:p><w:r><w:t>Body.</w:t></w:r><w:r><w:AlternateContent>"
        f"<w:Choice>{box}</w:Choice><w:Fallback>{box}</w:Fallback>"
        "</w:AlternateContent></w:r></w:p>"
    )
    assert docx_text(make_docx(body)) == "Body.\n\nPull quote."


def test_docx_with_a_dtd_is_refused() -> None:
    bomb = '<!DOCTYPE x [<!ENTITY a "boom"><!ENTITY b "&a;&a;">]>'
    with pytest.raises(UnreadableDocument, match="damaged"):
        docx_text(make_docx(_p("&b;"), prolog=bomb))


def test_docx_unpacked_size_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docx_module, "MAX_PART_BYTES", 5_000)
    with pytest.raises(UnreadableDocument, match="too large"):
        docx_text(make_docx(_p("a" * 10_000)))


def test_damaged_empty_and_locked_docx() -> None:
    other_zip = io.BytesIO()
    with zipfile.ZipFile(other_zip, "w") as archive:
        archive.writestr("readme.txt", "hello")
    for data in (b"", b"not a zip", other_zip.getvalue()):
        with pytest.raises(UnreadableDocument, match="damaged"):
            docx_text(data)
    with pytest.raises(UnreadableDocument, match="no text"):
        docx_text(make_docx(_p("")))
    with pytest.raises(UnreadableDocument, match="password"):
        docx_text(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")


# ---------------------------------------------------------------------------
# Choosing the reader
# ---------------------------------------------------------------------------


def test_text_file_loses_its_bom_and_windows_line_ends(tmp_path: Path) -> None:
    path = tmp_path / "draft.MD"
    path.write_bytes(b"\xef\xbb\xbfOne.\r\nTwo.")
    assert read_document(str(path), allowed=DOCUMENT_SUFFIXES) == "One.\nTwo."


@pytest.mark.parametrize("name", ["draft.doc", "draft.pages", "draft.odt"])
def test_other_word_processor_files_say_what_to_do(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_bytes(b"x")
    with pytest.raises(UnreadableDocument, match=r"save it as \.docx or PDF"):
        read_document(str(path))


def test_allowed_kinds_apply_to_the_real_file_behind_a_link(tmp_path: Path) -> None:
    secret = tmp_path / "id_rsa"
    secret.write_text("PRIVATE KEY")
    link = tmp_path / "draft.txt"
    link.symlink_to(secret)
    for path in (secret, link):
        with pytest.raises(UnreadableDocument, match="cannot be reviewed") as caught:
            read_document(str(path), allowed=DOCUMENT_SUFFIXES)
        assert "PRIVATE" not in str(caught.value)


def test_missing_empty_binary_and_oversized_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "draft.txt"
    with pytest.raises(UnreadableDocument, match="file not found"):
        read_document(str(path))
    with pytest.raises(UnreadableDocument, match="not a file"):
        read_document(str(tmp_path))
    path.write_text("  \n")
    with pytest.raises(UnreadableDocument, match="empty"):
        read_document(str(path))
    path.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(UnreadableDocument, match="not UTF-8"):
        read_document(str(path))
    monkeypatch.setattr(reader_module, "MAX_FILE_BYTES", 2)
    with pytest.raises(UnreadableDocument, match="larger than"):
        read_document(str(path))
