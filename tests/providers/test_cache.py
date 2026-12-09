"""The review cache's stores and the caching search and fetch wrappers (#13)."""

from __future__ import annotations

import json
import stat
from datetime import timedelta
from pathlib import Path

import pytest

from secondread.contracts import (
    BlockedURLError,
    Evidence,
    FetchError,
    ProviderError,
    SearchResult,
    Verdict,
)
from secondread.contracts.models import utcnow
from secondread.providers import cache as cache_module
from secondread.providers.cache import (
    CACHE_VERSION,
    CachedVerdict,
    CachingFetcher,
    CachingSearchClient,
    DiskCache,
    VerdictCache,
)
from secondread.providers.fetch import HttpFetcher
from secondread.testing.fakes import FakeFetcher, FakeSearch

URL = "https://example.com/page"
HITS = [SearchResult(url=URL, title="Example", snippet="A snippet.", rank=1)]


def _files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.json"))


def _later(monkeypatch: pytest.MonkeyPatch, hours: float) -> None:
    moment = utcnow() + timedelta(hours=hours)
    monkeypatch.setattr(cache_module, "utcnow", lambda: moment)


# -- DiskCache ------------------------------------------------------------------


def test_round_trip_with_owner_only_permissions(tmp_path: Path):
    directory = tmp_path / "secondread" / "review" / "search"
    store = DiskCache(directory, ttl=timedelta(hours=1), label="test")
    key = DiskCache.key_of("a", 1)
    assert store.get(key) is None
    assert store.put(key, {"x": [1, 2]})
    assert store.get(key) == {"x": [1, 2]}
    for created in (directory, directory.parent, directory.parent.parent):
        assert stat.S_IMODE(created.stat().st_mode) == 0o700
    [entry] = _files(directory)
    assert stat.S_IMODE(entry.stat().st_mode) == 0o600
    assert entry.name == f"{key}.json"


def test_entries_expire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = DiskCache(tmp_path, ttl=timedelta(hours=24), label="test")
    store.put("k", 1)
    _later(monkeypatch, 23)
    assert store.get("k") == 1
    _later(monkeypatch, 25)
    assert store.get("k") is None


def test_entries_from_the_future_are_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = DiskCache(tmp_path, ttl=timedelta(hours=24), label="test")
    store.put("k", 1)
    _later(monkeypatch, -1)
    assert store.get("k") is None


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        json.dumps({"version": CACHE_VERSION}),
        json.dumps({"version": "0", "saved_at": "2026-01-01T00:00:00Z", "value": 1}),
    ],
)
def test_unreadable_or_other_version_entries_are_ignored(tmp_path: Path, content: str):
    store = DiskCache(tmp_path, ttl=timedelta(hours=24), label="test")
    (tmp_path / "k.json").write_text(content, "utf-8")
    assert store.get("k") is None


def test_keys_do_not_collide():
    assert DiskCache.key_of("a b") != DiskCache.key_of("a", "b")
    assert DiskCache.key_of("a", 1) == DiskCache.key_of("a", 1)


def test_ttl_must_be_positive(tmp_path: Path):
    with pytest.raises(ValueError):
        DiskCache(tmp_path, ttl=timedelta(0), label="test")


def test_a_failed_write_is_skipped(tmp_path: Path):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory", "utf-8")
    store = DiskCache(blocker / "cache", ttl=timedelta(hours=1), label="test")
    assert store.put("k", 1) is False
    assert store.get("k") is None


# -- search ---------------------------------------------------------------------


async def test_search_hit_and_miss(tmp_path: Path):
    inner = FakeSearch({"liverpool": HITS})
    client = CachingSearchClient(inner, tmp_path, provider="tavily")

    assert await client.search("liverpool points", k=5) == HITS  # miss
    assert await client.search("liverpool  points", k=5) == HITS  # hit (same words)
    assert client.peek("liverpool points", 5) == HITS
    assert inner.queries == ["liverpool points"]
    assert (client.hits, client.misses) == (2, 1)


async def test_search_key_has_provider_query_and_k(tmp_path: Path):
    inner = FakeSearch({"liverpool": HITS})
    await CachingSearchClient(inner, tmp_path, provider="tavily").search("liverpool", k=5)
    assert CachingSearchClient(inner, tmp_path, provider="anthropic").peek("liverpool", 5) is None
    client = CachingSearchClient(inner, tmp_path, provider="tavily")
    assert client.peek("liverpool", 3) is None
    assert client.peek("liverpool fc", 5) is None
    assert client.peek("liverpool", 5) == HITS


async def test_search_errors_are_not_cached(tmp_path: Path):
    failing = CachingSearchClient(
        FakeSearch(error=ProviderError("search: server error (HTTP 500)")),
        tmp_path,
        provider="tavily",
    )
    with pytest.raises(ProviderError):
        await failing.search("liverpool", k=5)
    assert _files(tmp_path) == []


async def test_expired_search_goes_to_the_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    inner = FakeSearch({"liverpool": HITS})
    client = CachingSearchClient(inner, tmp_path, provider="tavily", ttl_hours=2)
    await client.search("liverpool", k=5)
    _later(monkeypatch, 3)
    await client.search("liverpool", k=5)
    assert inner.queries == ["liverpool", "liverpool"]


async def test_search_wrapper_closes_the_inner_client(tmp_path: Path):
    class Closable(FakeSearch):
        closed = False

        async def aclose(self) -> None:
            self.closed = True

    inner = Closable()
    client = CachingSearchClient(inner, tmp_path, provider="tavily")
    await client.aclose()
    assert inner.closed


# -- pages ----------------------------------------------------------------------


async def test_page_hit_and_miss(tmp_path: Path):
    inner = FakeFetcher(dict({URL: "Readable page text."}.items()))
    fetcher = CachingFetcher(inner, tmp_path)
    first = await fetcher.fetch(URL)
    second = await fetcher.fetch(URL)
    assert first == second
    assert inner.fetched == [URL]
    assert (fetcher.hits, fetcher.misses) == (1, 1)


async def test_failed_fetches_are_not_cached(tmp_path: Path):
    inner = FakeFetcher()
    fetcher = CachingFetcher(inner, tmp_path)
    for _ in range(2):
        with pytest.raises(FetchError):
            await fetcher.fetch(URL)
    assert inner.fetched == [URL, URL]
    assert _files(tmp_path) == []


async def test_uncached_fetches_still_pass_the_ssrf_guard(tmp_path: Path):
    fetcher = CachingFetcher(HttpFetcher(), tmp_path)
    try:
        for url in ("http://127.0.0.1/", "http://localhost/admin"):
            with pytest.raises(BlockedURLError):
                await fetcher.fetch(url)
    finally:
        await fetcher.aclose()
    assert _files(tmp_path) == []


async def test_expired_page_is_fetched_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    inner = FakeFetcher(dict({URL: "Readable page text."}.items()))
    fetcher = CachingFetcher(inner, tmp_path, ttl_hours=24)
    await fetcher.fetch(URL)
    _later(monkeypatch, 25)
    await fetcher.fetch(URL)
    assert inner.fetched == [URL, URL]


# -- verdicts -------------------------------------------------------------------


def test_verdict_round_trip(tmp_path: Path):
    cache = VerdictCache(tmp_path)
    verdict = CachedVerdict(
        verdict=Verdict.VERIFIED,
        evidence=[Evidence(url=URL, title="Example", excerpt="99 points", is_primary=True)],
        confidence=0.9,
        note="Matches the table.",
    )
    key = DiskCache.key_of("verdict", "claim")
    assert cache.get(key) is None
    assert cache.put(key, verdict)
    assert cache.get(key) == verdict


def test_a_verdict_entry_of_the_wrong_shape_is_ignored(tmp_path: Path):
    cache = VerdictCache(tmp_path)
    cache.cache.put("k", {"verdict": "not-a-verdict"})
    assert cache.get("k") is None


def test_stored_lists_fresh_readable_verdicts(tmp_path: Path):
    cache = VerdictCache(tmp_path / "verdicts")
    assert cache.stored() == []
    cache.put("a", CachedVerdict(claim="The bridge opened in 1932.", verdict=Verdict.VERIFIED))
    cache.put("b", CachedVerdict(claim="It is 503 metres long.", verdict=Verdict.WRONG))
    (tmp_path / "verdicts" / "c.json").write_text("{not json", "utf-8")
    assert sorted(v.claim for v in cache.stored()) == [
        "It is 503 metres long.",
        "The bridge opened in 1932.",
    ]
