"""Reuse the claims of an earlier review of the same text.

Which claims the extractor pulls out varies from run to run, and that is the
largest source of differences between two reviews of the same draft (see
``docs/ARCHITECTURE.md``, "Known limits"). ``CachingExtractor`` wraps the extractor:
the first review of a text stores its ``AgentResult`` on disk, and a later
review of exactly the same text and profile reuses it, so every later step
starts from the same claims.

Opt-in (``SECONDREAD_EXTRACTION_CACHE=<directory>``), because it stores claim
text from the document on disk. Files are named by a SHA-256 of the profile
and text, written with owner-only permissions, and a file that does not parse
is ignored. Only a successful extraction is stored.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import tempfile
from pathlib import Path

from pydantic import ValidationError

from secondread.contracts import Agent, AgentResult, ReviewContext, Usage

log = logging.getLogger(__name__)

CACHE_VERSION = "1"
"""Bump when extraction changes, so older entries are not reused."""

REUSED_NOTE = "claims reused from an earlier review of the same text"


def cache_key(profile: str, text: str) -> str:
    """The cache file stem for a document's text under ``profile``."""
    digest = hashlib.sha256()
    for part in (CACHE_VERSION, profile, text):
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


class CachingExtractor:
    """``Agent`` wrapper that stores and reuses extraction results by text."""

    def __init__(self, inner: Agent, directory: Path | str) -> None:
        self.inner = inner
        self.directory = Path(directory).expanduser()

    @property
    def name(self) -> str:
        """The wrapped extractor's name."""
        return self.inner.name

    def _path(self, ctx: ReviewContext) -> Path:
        return self.directory / f"{cache_key(str(ctx.profile), ctx.document.text)}.json"

    async def run(self, ctx: ReviewContext) -> AgentResult:
        """A stored result for this exact text, or a fresh extraction (then stored)."""
        path = self._path(ctx)
        cached = self._load(path)
        if cached is not None:
            notes = [*cached.notes, REUSED_NOTE]
            return cached.model_copy(update={"usage": Usage(), "notes": notes})
        result = await self.inner.run(ctx)
        if result.error is None:
            self._store(path, result)
        return result

    def _load(self, path: Path) -> AgentResult | None:
        try:
            return AgentResult.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, ValidationError) as exc:
            log.info("extraction cache: ignoring unreadable entry (%s)", type(exc).__name__)
            return None

    def _store(self, path: Path, result: AgentResult) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=".tmp-", suffix=".json")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(result.model_dump_json())
                os.chmod(tmp, 0o600)
                os.replace(tmp, path)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp)
        except OSError as exc:
            log.info("extraction cache: could not store an entry (%s)", type(exc).__name__)
