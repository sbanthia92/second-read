"""Real search, fetch and failure paths (tests 6-10 of issue #51)."""

from __future__ import annotations

import asyncio

import pytest

from secondread.contracts import (
    AuthError,
    Document,
    Profile,
    Report,
    ResearchAction,
    SearchResult,
    Verdict,
)
from secondread.pipeline import run_review
from secondread.providers.fetch import HttpFetcher
from secondread.providers.search import make_search_client
from secondread.providers.search.tavily import TavilySearch
from secondread.registry import (
    SEARCH_PROXY_ENV,
    aclose_registry,
    build_registry,
    build_registry_from_env,
    resolve_env_config,
)
from secondread.testing.fakes import FakeSearch
from tests.integration import fixtures as fx
from tests.integration.helpers import (
    ANTHROPIC_KEY,
    BUDGET,
    COST,
    STRONG_MODEL_ENV,
    TAVILY_KEY,
    describe,
    entries_in,
    ignore_progress,
    require,
    review,
    review_env,
)

pytestmark = pytest.mark.integration

SEARCH_PROVIDER_ENV = "SECONDREAD_SEARCH_PROVIDER"
STABLE_PAGE = "https://en.wikipedia.org/wiki/Eiffel_Tower"


def _assert_verified_with_source(doc: Document, report: Report) -> None:
    entries = entries_in(report, doc, fx.TRUE_CLAIM)
    verified = [e for e in entries if e.verdict is Verdict.VERIFIED and e.verdict_evidence]
    assert verified, describe(report)


async def test_06_tavily_search_path_works() -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY), **{SEARCH_PROVIDER_ENV: "tavily"})
    # Never put `env` inside an assert: pytest would print it, keys included.
    provider = resolve_env_config(env).search_provider
    assert provider == "tavily"
    async with make_search_client("tavily", env[TAVILY_KEY]) as client:
        results = await client.search("Eiffel Tower completed 1889", k=3)
    assert results and all(r.url.startswith(("http://", "https://")) for r in results)
    doc, report = await review(fx.TRUE_CLAIM, Profile.OPINION, env, label="true claim")
    assert report.usage.search_calls > 0, describe(report)
    _assert_verified_with_source(doc, report)


async def test_07_anthropic_search_fallback_works() -> None:
    env = review_env(require(ANTHROPIC_KEY), **{TAVILY_KEY: None, SEARCH_PROVIDER_ENV: None})
    # Never put `env` inside an assert: pytest would print it, keys included.
    provider = resolve_env_config(env).search_provider
    assert provider == "anthropic"
    doc, report = await review(
        fx.TRUE_CLAIM, Profile.OPINION, env, label="true claim (anthropic search)"
    )
    assert report.usage.search_calls > 0, describe(report)
    _assert_verified_with_source(doc, report)


async def test_08a_rejected_search_key_is_a_clear_error() -> None:
    """A rejected key fails the review loudly (by design, see ``authwatch``)."""
    env = review_env(
        require(ANTHROPIC_KEY),
        **{TAVILY_KEY: fx.BAD_TAVILY_KEY, SEARCH_PROVIDER_ENV: "tavily"},
    )
    with pytest.raises(AuthError) as caught:
        # cache=False: test 1's good review has the same cache key.
        await review(fx.TRUE_CLAIM, Profile.OPINION, env, label="bad search key", cache=False)
    message = str(caught.value)
    assert "tavily" in message.lower()
    assert fx.BAD_TAVILY_KEY not in message


async def test_08b_search_outage_gives_an_incomplete_review_with_a_reason() -> None:
    """Search that cannot be reached degrades the review instead of passing it."""
    env = review_env(require(ANTHROPIC_KEY))
    unreachable = TavilySearch("unused-key", base_url="http://127.0.0.1:9/search")
    registry = build_registry(
        llm_provider="anthropic",
        llm_api_key=env[ANTHROPIC_KEY],
        search=unreachable,
        models={"strong": env[STRONG_MODEL_ENV]},
    )
    doc = Document.from_text(fx.TRUE_CLAIM)
    try:
        report = await run_review(
            doc, Profile.OPINION, ignore_progress, registry=registry, budget=BUDGET
        )
    finally:
        await aclose_registry(registry)
    COST.record("search outage", report.usage)
    assert not report.verdict_line.startswith(("Ready", "Nearly ready")), describe(report)
    assert report.notes, describe(report)
    assert not any(e.verdict is Verdict.VERIFIED for e in report.ledger.entries.values()), describe(
        report
    )


async def test_09_fetcher_opens_a_real_page_and_the_review_cites_it() -> None:
    """The search result is fixed and has no snippet, so only the fetched page can
    back the claim. With live search the review may rightly cite other results'
    snippets (some sites refuse the fetcher), which says nothing about fetching."""
    env = review_env(require(ANTHROPIC_KEY))
    async with HttpFetcher() as fetcher:
        page = await fetcher.fetch(STABLE_PAGE)
    assert page.status == 200
    assert page.title
    assert len(page.text) > 500

    registry = build_registry(
        llm_provider="anthropic",
        llm_api_key=env[ANTHROPIC_KEY],
        search=FakeSearch(default=[SearchResult(url=STABLE_PAGE, title="Eiffel Tower")]),
        models={"strong": env[STRONG_MODEL_ENV]},
    )
    doc = Document.from_text(fx.TRUE_CLAIM)
    try:
        report = await run_review(
            doc, Profile.OPINION, ignore_progress, registry=registry, budget=BUDGET
        )
    finally:
        await aclose_registry(registry)
    COST.record("fetched page", report.usage)
    entries = entries_in(report, doc, fx.TRUE_CLAIM)
    fetched = {
        step.input
        for e in entries
        for step in e.research_trail
        if step.action is ResearchAction.FETCH_PAGE and step.evidence_urls
    }
    assert STABLE_PAGE in fetched, describe(report)
    cited = {ev.url for e in entries for ev in e.verdict_evidence}
    assert STABLE_PAGE in cited, describe(report)


class _TunnelProxy:
    """A local HTTP CONNECT proxy that tunnels traffic and records each target.

    Only ``host:port`` targets are recorded; no request content is read, so
    API keys never pass through this code in the clear.
    """

    def __init__(self) -> None:
        self.targets: list[str] = []
        self._server: asyncio.Server | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    async def _pipe(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        method, target, _ = head.split(b"\r\n", 1)[0].decode("latin-1").split(" ", 2)
        if method != "CONNECT":
            writer.write(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        self.targets.append(target)
        host, port = target.rsplit(":", 1)
        try:
            up_reader, up_writer = await asyncio.open_connection(host, int(port))
        except OSError:
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await writer.drain()
        for task in (
            asyncio.create_task(self._pipe(reader, up_writer)),
            asyncio.create_task(self._pipe(up_reader, writer)),
        ):
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def __aenter__(self) -> str:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}"

    async def __aexit__(self, *exc: object) -> None:
        assert self._server is not None
        self._server.close()
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self._server.wait_closed()


def _hosts(targets: list[str]) -> set[str]:
    return {t.rsplit(":", 1)[0] for t in targets}


async def test_10_search_proxy_off_and_on_fetcher_never_proxied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With SECONDREAD_SEARCH_PROXY unset, search goes direct; set, search uses
    the proxy; the page fetcher never does."""
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY), **{SEARCH_PROVIDER_ENV: "tavily"})
    proxy = _TunnelProxy()
    async with proxy as proxy_url:
        # Proxy variables in the process environment must change nothing:
        # every client here is built with trust_env=False.
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
            monkeypatch.setenv(var, proxy_url)

        # Off (the default): search connects directly.
        off_env = {k: v for k, v in env.items() if k != SEARCH_PROXY_ENV}
        registry = build_registry_from_env(off_env)
        try:
            assert isinstance(registry.search, TavilySearch)
            assert registry.search.uses_proxy is False
            results = await registry.search.search("Eiffel Tower completed 1889", k=3)
            assert results
            assert proxy.targets == [], "search used a proxy with the setting unset"
            page = await registry.fetcher.fetch(STABLE_PAGE)
            assert page.status == 200
            assert proxy.targets == [], "the fetcher used a proxy"
        finally:
            await aclose_registry(registry)

        # On: search goes through the proxy; the fetcher still never does.
        registry = build_registry_from_env({**env, SEARCH_PROXY_ENV: proxy_url})
        try:
            assert isinstance(registry.search, TavilySearch)
            assert registry.search.uses_proxy is True
            results = await registry.search.search("Eiffel Tower completed 1889", k=3)
            assert results and all(r.url.startswith(("http://", "https://")) for r in results)
            search_hosts = _hosts(proxy.targets)
            assert search_hosts == {"api.tavily.com"}, sorted(search_hosts)
            before = len(proxy.targets)
            page = await registry.fetcher.fetch(STABLE_PAGE)
            assert page.status == 200
            assert len(proxy.targets) == before, "the fetcher used the search proxy"
        finally:
            await aclose_registry(registry)
