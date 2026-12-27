"""The one error the document readers raise."""

from __future__ import annotations

from secondread.contracts import SecondReadError


class UnreadableDocument(SecondReadError):
    """The file cannot be read as a draft. The message never quotes the document."""
