"""Read a draft from a file: PDF, Word (.docx) or plain text."""

from secondread.documents.errors import UnreadableDocument
from secondread.documents.reader import (
    DOCUMENT_SUFFIXES,
    MAX_FILE_BYTES,
    TEXT_SUFFIXES,
    read_document,
)

__all__ = [
    "DOCUMENT_SUFFIXES",
    "MAX_FILE_BYTES",
    "TEXT_SUFFIXES",
    "UnreadableDocument",
    "read_document",
]
