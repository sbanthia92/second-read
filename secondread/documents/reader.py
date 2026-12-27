"""``read_document``: a file path in, the draft's text out.

The suffix decides the format. PDF and Word files become plain text with
Markdown headings and list items, the shape the agents already read. Anything
else is read as UTF-8 text; ``allowed`` limits which suffixes are accepted
(the MCP tool passes ``DOCUMENT_SUFFIXES``, because there a model picks the path).
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

from secondread.documents.docx import docx_text
from secondread.documents.errors import UnreadableDocument
from secondread.documents.pdf import pdf_text

MAX_FILE_BYTES = 25_000_000
TEXT_SUFFIXES = frozenset(
    {".md", ".markdown", ".mdx", ".txt", ".text", ".rst", ".adoc", ".asciidoc"}
)
DOCUMENT_SUFFIXES = TEXT_SUFFIXES | {".pdf", ".docx"}
_CONVERT_FIRST = frozenset({".doc", ".docm", ".dotx", ".odt", ".rtf", ".pages", ".gdoc"})


def read_document(path_arg: str, *, allowed: Collection[str] | None = None) -> str:
    """The text of the file at ``path_arg`` (``~`` is expanded, symlinks followed).

    Raises ``UnreadableDocument`` when it is missing, too large, of a kind that
    is not read, damaged, password-protected, scanned or empty.
    """
    try:
        path = Path(path_arg).expanduser().resolve()
        if not path.exists():
            raise UnreadableDocument(f"file not found: {path_arg}")
        if not path.is_file():
            raise UnreadableDocument(f"not a file: {path_arg}")
        # The suffix of the real file, so a link cannot dress up another kind of file.
        suffix = path.suffix.lower()
        if suffix in _CONVERT_FIRST:
            raise UnreadableDocument(
                f"{suffix} files are not read; save it as .docx or PDF and try again"
            )
        if allowed is not None and suffix not in allowed:
            raise UnreadableDocument(
                f"{suffix or 'files without an extension'} cannot be reviewed; "
                "use a PDF, Word (.docx), Markdown or text file"
            )
        if path.stat().st_size > MAX_FILE_BYTES:
            raise UnreadableDocument(
                f"file is larger than {MAX_FILE_BYTES // 1_000_000} MB: {path_arg}"
            )
        data = path.read_bytes()
    except (OSError, RuntimeError, ValueError) as exc:
        reason = getattr(exc, "strerror", None) or type(exc).__name__
        raise UnreadableDocument(f"could not read {path_arg}: {reason}") from None

    if suffix == ".pdf":
        text = pdf_text(data)
    elif suffix == ".docx":
        text = docx_text(data)
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise UnreadableDocument(f"file is not UTF-8 text: {path_arg}") from None
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise UnreadableDocument(f"file is empty: {path_arg}")
    return text
