"""What the page says when a review cannot start or fails.

Same promise as ``secondread.mcp_local.errors``: no API key and no document text.
The wording differs because the reader is on a web page, not editing a config file.
"""

from __future__ import annotations

from secondread.contracts import (
    AuthError,
    BlockedURLError,
    DocumentTooLong,
    FetchError,
    MissingSetup,
    ProviderError,
    RateLimitError,
    SecondReadError,
)
from secondread.documents import UnreadableDocument


class BadRequest(SecondReadError):
    """The request cannot be used. The message is shown as it is."""


def web_message(exc: BaseException) -> str:
    """A message for the person, from any exception a review can raise."""
    if isinstance(exc, BadRequest | DocumentTooLong):
        return str(exc)
    if isinstance(exc, UnreadableDocument):
        text = str(exc)
        return f"That file could not be read: {text}."
    if isinstance(exc, MissingSetup):
        return "Add your Anthropic key first."
    if isinstance(exc, BlockedURLError):
        return "That link cannot be opened. Only public web pages work. Paste the text instead."
    if isinstance(exc, FetchError):
        return "That page could not be opened. Check the link, or paste the text instead."
    if isinstance(exc, AuthError):
        return (
            "One of your keys was turned down. Check that both keys are right "
            "and that your Anthropic account has credit."
        )
    if isinstance(exc, RateLimitError):
        return "Anthropic or Tavily is limiting requests on your key. Try again in a few minutes."
    if isinstance(exc, TimeoutError):
        return "The review took too long and was stopped. Try a shorter draft."
    if isinstance(exc, ProviderError):
        return "Anthropic or Tavily had a problem. Try again in a few minutes."
    return "Something went wrong and the review stopped. Try again."
