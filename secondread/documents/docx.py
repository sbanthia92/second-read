"""Text of a Word ``.docx`` file, using only the standard library.

A ``.docx`` is a zip of XML parts. This reads the main part in document order:
headings become ``#`` lines, list items ``- `` lines, table rows ``| a | b |``.
The draft is read as it would look with every tracked change accepted: inserted
text is in, deleted and moved-away text is out. Hidden text, comments, headers,
footers and footnotes are left out.

The file is untrusted: part sizes are capped (zip bombs) and a DTD is refused
(entity expansion).
"""

from __future__ import annotations

import io
import re
import zipfile
import zlib
from collections.abc import Iterator
from xml.etree import ElementTree as ET

from secondread.documents.errors import UnreadableDocument

MAX_PART_BYTES = 50_000_000
_MAIN_TYPE = "wordprocessingml.document.main+xml"
_DAMAGED = "the Word file is damaged or is not a .docx file"
_PROTECTED = "the Word file is password-protected; save a copy without a password"
_OLE_MAGIC = b"\xd0\xcf\x11\xe0"
"""A .docx with a password is an OLE container, not a zip."""

_SKIP = frozenset({"del", "moveFrom", "Fallback", "pPr", "rPr", "sectPr", "tblPr", "instrText"})
_HEADING = re.compile(r"heading (\d)$")
_SPACES = re.compile(r"[ \t\xa0]+")


def _name(node: ET.Element) -> str:
    """The tag without its namespace (transitional and strict files differ in it)."""
    return node.tag.rpartition("}")[2]


def _child(node: ET.Element | None, name: str) -> ET.Element | None:
    if node is None:
        return None
    return next((c for c in node if _name(c) == name), None)


def _val(node: ET.Element | None, attribute: str = "val") -> str:
    if node is None:
        return ""
    return next((v for k, v in node.attrib.items() if k.rpartition("}")[2] == attribute), "")


def _is_on(node: ET.Element | None) -> bool:
    return node is not None and _val(node).lower() not in {"0", "false", "off"}


def _is_hidden(run: ET.Element) -> bool:
    return _is_on(_child(_child(run, "rPr"), "vanish"))


def _parse(archive: zipfile.ZipFile, name: str) -> ET.Element:
    with archive.open(name) as part:
        data = part.read(MAX_PART_BYTES + 1)
    if len(data) > MAX_PART_BYTES:
        raise UnreadableDocument("the Word file is too large when unpacked")
    parser: ET.XMLParser = ET.XMLParser(target=_NoDoctype())
    parser.feed(data)
    root: ET.Element = parser.close()
    return root


class _NoDoctype(ET.TreeBuilder):
    """Stops at a DTD, before any entity in it can be expanded."""

    def doctype(self, *_: object) -> None:
        raise UnreadableDocument(_DAMAGED)


def _main_part(archive: zipfile.ZipFile) -> str:
    for override in _parse(archive, "[Content_Types].xml"):
        if _val(override, "ContentType").endswith(_MAIN_TYPE):
            return _val(override, "PartName").lstrip("/")
    return "word/document.xml"


class _Styles:
    """Heading level and list membership by paragraph style."""

    def __init__(self, root: ET.Element | None) -> None:
        self.level: dict[str, int] = {}
        self.is_list: set[str] = set()
        for style in root if root is not None else ():
            if _name(style) != "style":
                continue
            style_id = _val(style, "styleId")
            name = _val(_child(style, "name")).lower()
            if match := _HEADING.match(name):
                self.level[style_id] = int(match.group(1))
            elif name == "title":
                self.level[style_id] = 1
            elif name.startswith(("list bullet", "list number")):
                self.is_list.add(style_id)


def _run_text(node: ET.Element) -> Iterator[str]:
    """Visible text under ``node``, without that of paragraphs nested in it."""
    for child in node:
        name = _name(child)
        if name == "t":
            yield child.text or ""
        elif name in {"tab", "ptab"}:
            yield " "
        elif name in {"br", "cr"}:
            yield "\n" if _val(child, "type") in {"", "textWrapping"} else " "
        elif name == "noBreakHyphen":
            yield "-"
        elif name not in _SKIP and name != "p" and not _is_hidden(child):
            yield from _run_text(child)


def _plain(paragraph: ET.Element) -> str:
    lines = "".join(_run_text(paragraph)).split("\n")
    return "\n".join(s for line in lines if (s := _SPACES.sub(" ", line).strip()))


def _paragraph(paragraph: ET.Element, styles: _Styles) -> str:
    text = _plain(paragraph)
    if not text:
        return ""
    properties = _child(paragraph, "pPr")
    style = _val(_child(properties, "pStyle"))
    outline = _val(_child(properties, "outlineLvl"))
    level = styles.level.get(style, 0)
    if not level and outline.isdigit() and int(outline) < 9:
        level = int(outline) + 1
    if level:
        return f"{'#' * min(level, 6)} {text.replace(chr(10), ' ')}"
    numbering = _child(properties, "numPr")
    if style in styles.is_list or (
        numbering is not None and _val(_child(numbering, "numId")) != "0"
    ):
        return f"- {text}"
    return text


def _row(row: ET.Element) -> str:
    cells = [
        " ".join(t.replace("\n", " ") for p in _find(cell, "p") if (t := _plain(p)))
        for cell in _find(row, "tc")
    ]
    return f"| {' | '.join(cells)} |" if any(cells) else ""


def _find(node: ET.Element, name: str) -> Iterator[ET.Element]:
    """Descendants called ``name`` in document order, not looking inside a match."""
    for child in node:
        if _name(child) == name:
            yield child
        elif _name(child) not in _SKIP:
            yield from _find(child, name)


def _blocks(node: ET.Element, styles: _Styles) -> Iterator[str]:
    for child in node:
        name = _name(child)
        if name == "p":
            yield _paragraph(child, styles)
            yield from _blocks(child, styles)  # text boxes anchored in the paragraph
        elif name == "tbl":
            yield "\n".join(r for row in _find(child, "tr") if (r := _row(row)))
        elif name not in _SKIP:
            yield from _blocks(child, styles)


def _join(blocks: Iterator[str]) -> str:
    """Blank line between blocks, except inside a list."""
    out: list[str] = []
    for block in blocks:
        if not block:
            continue
        if out:
            out.append("\n" if block.startswith("- ") and out[-1].startswith("- ") else "\n\n")
        out.append(block)
    return "".join(out)


def docx_text(data: bytes) -> str:
    """The text of a ``.docx`` file. Raises ``UnreadableDocument``."""
    if data.startswith(_OLE_MAGIC):
        raise UnreadableDocument(_PROTECTED)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            main = _main_part(archive)
            styles_part = f"{main.rpartition('/')[0]}/styles.xml".lstrip("/")
            has_styles = styles_part in archive.namelist()
            styles = _Styles(_parse(archive, styles_part) if has_styles else None)
            text = _join(_blocks(_parse(archive, main), styles))
    except (
        zipfile.BadZipFile,
        zlib.error,
        ET.ParseError,
        KeyError,
        EOFError,
        NotImplementedError,  # unknown compression method
        RecursionError,
        RuntimeError,  # an encrypted zip entry
    ):
        raise UnreadableDocument(_DAMAGED) from None
    if not text.strip():
        raise UnreadableDocument("the Word file has no text (is it only pictures?)")
    return text
