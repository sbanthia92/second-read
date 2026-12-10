"""Local review cache: search results, fetched pages and fact-check verdicts (issue #13).

Reviewing the same draft again used to re-run every search, page fetch and
verdict, even for claims that had not changed. That cost money, and a new
search could turn up different evidence, so two reviews of one draft could
disagree. This module keeps what a review fetched and decided, on this
machine only:

- ``CachingSearchClient`` wraps a ``SearchClient``. Results are keyed by the
  provider name, the query and ``k``. A hit costs no search call; the
  fact-checker reads it with ``peek`` first, so it costs no search budget either.
- ``CachingFetcher`` wraps a ``Fetcher``. Pages are keyed by the requested
  URL. A miss goes to the wrapped fetcher, so the SSRF guard runs on every
  fetch that is not served from the cache. Failed fetches are not stored.
- ``VerdictCache`` stores one fact-check verdict per key; the fact-checker
  builds the key from the claim, its context, the model, the prompt version and
  the profile (see ``secondread.agents.factcheck.agent``).

Entries are JSON files named by a SHA-256 hash of their key, written
atomically with owner-only permissions (directories 0700, files 0600). An entry
that is expired, does not parse, or was written by another ``CACHE_VERSION``
is ignored. Nothing here is ever uploaded, and there is no shared or remote
cache. Cached page text and snippets are untrusted data, exactly as when they
were first fetched.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from secondread.contracts import (
    Evidence,
    FetchedPage,
    Fetcher,
    Finding,
    ResearchStep,
    SearchClient,
    SearchResult,
    Verdict,
)
from secondread.contracts.models import utcnow

log = logging.getLogger(__name__)

__all__ = [
    "CACHE_VERSION",
    "DEFAULT_SEARCH_HOURS",
    "DEFAULT_VERDICT_HOURS",
    "CachedVerdict",
    "CachingFetcher",
    "CachingSearchClient",
    "DiskCache",
    "VerdictCache",
    "cache_hits",
    "peek_search",
]

CACHE_VERSION = "1"
"""Bump when the stored shape changes, so older entries are ignored."""
DEFAULT_SEARCH_HOURS = 24.0
"""How long search results and fetched pages are reused."""
DEFAULT_VERDICT_HOURS = 24.0
"""How long a fact-check verdict is reused."""

_SEARCH_RESULTS = TypeAdapter(list[SearchResult])


class _Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    saved_at: datetime
    value: Any


def _ensure_private_dir(path: Path) -> None:
    """Create ``path`` (and missing parents) with mode 0700."""
    missing: list[Path] = []
    current = path
    while not current.exists():
        missing.append(current)
        if current.parent == current:
            break
        current = current.parent
    for directory in reversed(missing):
        with contextlib.suppress(FileExistsError):
            directory.mkdir(mode=0o700)
    os.chmod(path, 0o700)


class DiskCache:
    """One directory of JSON entries that expire after ``ttl``.

    ``get`` returns the stored JSON value or None (missing, expired, unreadable
    or another version). ``put`` never raises: a write that fails is logged
    (exception type only) and skipped.
    """

    def __init__(self, directory: str | os.PathLike[str], *, ttl: timedelta, label: str) -> None:
        if ttl <= timedelta(0):
            raise ValueError("cache ttl must be positive")
        self.directory = Path(directory)
        self.ttl = ttl
        self.label = label

    @staticmethod
    def key_of(*parts: object) -> str:
        """A stable hash of the key parts (JSON-encoded, so ``("a b",)`` != ``("a", "b")``)."""
        raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":"), default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> Any | None:
        """The value stored under ``key`` if it is fresh, else None."""
        try:
            entry = _Entry.model_validate_json(self._path(key).read_text("utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, ValidationError) as exc:
            log.info("%s cache: ignoring unreadable entry (%s)", self.label, type(exc).__name__)
            return None
        if entry.version != CACHE_VERSION:
            return None
        age = utcnow() - entry.saved_at
        if age < timedelta(0) or age > self.ttl:
            return None
        return entry.value

    def put(self, key: str, value: Any) -> bool:
        """Store ``value`` (JSON-able) under ``key``; returns whether it was written."""
        entry = _Entry(version=CACHE_VERSION, saved_at=utcnow(), value=value)
        try:
            _ensure_private_dir(self.directory)
            fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=".tmp-", suffix=".json")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(entry.model_dump_json())
                os.chmod(tmp, 0o600)
                os.replace(tmp, self._path(key))
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp)
        except (OSError, TypeError, ValueError) as exc:
            log.info("%s cache: could not store an entry (%s)", self.label, type(exc).__name__)
            return False
        return True


def peek_search(search: object, query: str, k: int) -> list[SearchResult] | None:
    """Cached results for ``query`` if ``search`` (or a client it wraps) is a
    ``CachingSearchClient`` holding them, else None. Never calls a provider.

    Agents call this before charging the job's search budget: a cached search
    costs no search call and does not count toward the cap.
    """
    peek = getattr(search, "peek", None)
    if not callable(peek):
        return None
    cached = peek(query, k)
    return cached if isinstance(cached, list) else None


_WRAPPED_ATTRS = ("inner", "_inner")
_MAX_WRAPPERS = 8


def cache_hits(client: object) -> int:
    """How many lookups the review cache behind ``client`` has served.

    Follows ``inner``/``_inner`` through wrappers (such as the orchestrator's
    auth watch) to a ``CachingSearchClient`` or ``CachingFetcher``; 0 if there
    is none.
    """
    current: object | None = client
    for _ in range(_MAX_WRAPPERS):
        if isinstance(current, CachingSearchClient | CachingFetcher):
            return current.hits
        current = next((getattr(current, a) for a in _WRAPPED_ATTRS if hasattr(current, a)), None)
        if current is None:
            return 0
    return 0


class CachingSearchClient:
    """A ``SearchClient`` that reuses results for the same provider, query and ``k``.

    ``hits`` and ``misses`` count lookups through ``search`` and ``peek``;
    ``misses`` is the number of searches that reached the provider.
    """

    def __init__(
        self,
        inner: SearchClient,
        directory: str | os.PathLike[str],
        *,
        provider: str,
        ttl_hours: float = DEFAULT_SEARCH_HOURS,
    ) -> None:
        self.inner = inner
        self.provider = provider
        self.cache = DiskCache(directory, ttl=timedelta(hours=ttl_hours), label="search")
        self.hits = 0
        self.misses = 0

    def __repr__(self) -> str:
        return f"CachingSearchClient({self.inner!r})"

    def _key(self, query: str, k: int) -> str:
        return DiskCache.key_of("search", self.provider, " ".join(query.split()), k)

    def peek(self, query: str, k: int = 5) -> list[SearchResult] | None:
        """Cached results for ``query``, or None. Never calls the provider."""
        raw = self.cache.get(self._key(query, k))
        if raw is None:
            return None
        try:
            results = _SEARCH_RESULTS.validate_python(raw)
        except ValidationError:
            log.info("search cache: ignoring unreadable entry (ValidationError)")
            return None
        self.hits += 1
        return results

    async def search(self, query: str, *, k: int = 5) -> list[SearchResult]:
        """Cached results if fresh, else the provider's (then stored)."""
        cached = self.peek(query, k)
        if cached is not None:
            return cached
        self.misses += 1
        results = await self.inner.search(query, k=k)
        self.cache.put(self._key(query, k), _SEARCH_RESULTS.dump_python(results, mode="json"))
        return results

    @property
    def uses_proxy(self) -> bool:
        """Whether the wrapped client uses a proxy."""
        return bool(getattr(self.inner, "uses_proxy", False))

    async def aclose(self) -> None:
        """Close the wrapped client."""
        close = getattr(self.inner, "aclose", None)
        if callable(close):
            await close()


class CachingFetcher:
    """A ``Fetcher`` that reuses pages fetched for the same URL.

    A miss goes to the wrapped fetcher (with its SSRF guard); only successful
    fetches are stored.
    """

    def __init__(
        self,
        inner: Fetcher,
        directory: str | os.PathLike[str],
        *,
        ttl_hours: float = DEFAULT_SEARCH_HOURS,
    ) -> None:
        self.inner = inner
        self.cache = DiskCache(directory, ttl=timedelta(hours=ttl_hours), label="page")
        self.hits = 0
        self.misses = 0

    def __repr__(self) -> str:
        return f"CachingFetcher({self.inner!r})"

    async def fetch(self, url: str) -> FetchedPage:
        """The cached page if fresh, else a real fetch (then stored)."""
        key = DiskCache.key_of("page", url)
        raw = self.cache.get(key)
        if raw is not None:
            try:
                page = FetchedPage.model_validate(raw)
            except ValidationError:
                log.info("page cache: ignoring unreadable entry (ValidationError)")
            else:
                self.hits += 1
                return page
        self.misses += 1
        page = await self.inner.fetch(url)
        self.cache.put(key, page.model_dump(mode="json"))
        return page

    async def aclose(self) -> None:
        """Close the wrapped fetcher."""
        close = getattr(self.inner, "aclose", None)
        if callable(close):
            await close()


class CachedVerdict(BaseModel):
    """A fact-check verdict as stored: everything needed to replay it for a claim.

    ``findings`` and ``steps`` are re-attached to the current claim on reuse
    (new IDs, the claim's current span).
    """

    model_config = ConfigDict(extra="forbid")

    claim: str = ""
    """The claim's quoted text (for inspecting the cache; not part of the key)."""
    verdict: Verdict
    evidence: list[Evidence] = Field(default_factory=list)
    confidence: float | None = None
    note: str = ""
    findings: list[Finding] = Field(default_factory=list)
    steps: list[ResearchStep] = Field(default_factory=list)
    saved_at: datetime = Field(default_factory=utcnow)


class VerdictCache:
    """Fact-check verdicts keyed by a caller-built key (see ``DiskCache.key_of``)."""

    def __init__(
        self, directory: str | os.PathLike[str], *, ttl_hours: float = DEFAULT_VERDICT_HOURS
    ) -> None:
        self.cache = DiskCache(directory, ttl=timedelta(hours=ttl_hours), label="verdict")

    def get(self, key: str) -> CachedVerdict | None:
        """The verdict stored under ``key`` if it is fresh, else None."""
        raw = self.cache.get(key)
        if raw is None:
            return None
        try:
            return CachedVerdict.model_validate(raw)
        except ValidationError:
            log.info("verdict cache: ignoring unreadable entry (ValidationError)")
            return None

    def put(self, key: str, verdict: CachedVerdict) -> bool:
        """Store ``verdict`` under ``key``."""
        return self.cache.put(key, verdict.model_dump(mode="json"))

    def stored(self) -> list[CachedVerdict]:
        """Every fresh, readable verdict in the cache (for checks and inspection)."""
        out: list[CachedVerdict] = []
        if not self.cache.directory.is_dir():
            return out
        for path in sorted(self.cache.directory.glob("*.json")):
            verdict = self.get(path.stem)
            if verdict is not None:
                out.append(verdict)
        return out
