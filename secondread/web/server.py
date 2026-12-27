"""The web app: one page and a small API that runs reviews on the caller's keys.

- ``POST /api/review``: a draft (``text``, ``url`` or ``file``) as form data and the
  keys in ``X-Anthropic-Key`` and ``X-Tavily-Key``. Returns the review's ``id``.
- ``GET /api/review``: progress, then the report. ``DELETE`` stops and forgets it.
  Both take the id in ``X-Review-Id``, because URLs end up in logs.
- ``GET /api/busy``: whether a host that sleeps when idle should wait.

Keys are used for one review and never stored, logged or read from the server's
own environment. The caches that a local install keeps on disk are off, so no
draft leaves a trace here and one person's results never reach another.
"""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

from starlette.applications import Starlette
from starlette.datastructures import FormData, MutableHeaders, UploadFile
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from secondread.contracts import (
    Document,
    DocumentTooLong,
    Fetcher,
    Profile,
    ProgressCallback,
    ProgressEvent,
    ProgressStep,
    Report,
    SecondReadError,
)
from secondread.mcp_local.server import DEFAULT_MAX_WORDS, MAX_FOCUS_CHARS, MAX_URL_CHARS
from secondread.mcp_local.wiring import RegistryPipeline, fake_mode
from secondread.providers.fetch import HttpFetcher
from secondread.registry import (
    CLAIM_REUSE_ENV,
    REVIEW_CACHE_ENV,
    aclose_registry,
    build_registry_from_env,
)
from secondread.report import render_markdown
from secondread.web.errors import BadRequest, web_message
from secondread.web.jobs import JobStore, Rendered
from secondread.web.render import render_fragment
from secondread.web.uploads import read_upload

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
MAX_BODY_BYTES = 10_000_000
MAX_TEXT_BYTES = 1_000_000
_KEY = re.compile(r"[\x21-\x7e]{8,300}")

Review = Callable[
    [Mapping[str, str], Document, Profile, str | None, ProgressCallback], Awaitable[Report]
]
"""Runs one review on the given keys (named like the environment variables)."""

HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; "
        "img-src 'self'; connect-src 'self'; manifest-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "Strict-Transport-Security": "max-age=31536000",
    "X-Content-Type-Options": "nosniff",
}


class _Guard:
    """Security headers on every response, and a cap on the size of every request."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        seen = 0

        async def capped() -> Message:
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > MAX_BODY_BYTES:
                raise _TooLarge
            return message

        async def with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.update(HEADERS)
                headers["Cache-Control"] = (
                    "no-store" if scope["path"].startswith("/api/") else "no-cache"
                )
            await send(message)

        await self.app(scope, capped, with_headers)


class _TooLarge(BadRequest):
    def __init__(self) -> None:
        super().__init__(f"That file is too large. The limit is {MAX_BODY_BYTES // 1_000_000} MB.")


def _keys(request: Request) -> dict[str, str]:
    """The caller's keys, shaped like the environment the registry reads."""
    keys = {
        "ANTHROPIC_API_KEY": request.headers.get("x-anthropic-key", "").strip(),
        "TAVILY_API_KEY": request.headers.get("x-tavily-key", "").strip(),
    }
    if not keys["ANTHROPIC_API_KEY"]:
        raise BadRequest("Add your Anthropic key first.")
    if not keys["TAVILY_API_KEY"]:
        del keys["TAVILY_API_KEY"]
    if not all(_KEY.fullmatch(key) for key in keys.values()):
        raise BadRequest("One of the keys does not look right. Copy it again.")
    return keys


def _field(form: FormData, name: str) -> str:
    value = form.get(name)
    return value.strip() if isinstance(value, str) else ""


async def review_with_keys(
    keys: Mapping[str, str],
    document: Document,
    profile: Profile,
    focus: str | None,
    on_progress: ProgressCallback,
) -> Report:
    """The real pipeline on one person's keys, with its clients closed afterwards."""
    # Only the caller's keys go in, never os.environ, and nothing is cached on disk.
    registry = build_registry_from_env({**keys, REVIEW_CACHE_ENV: "off", CLAIM_REUSE_ENV: "off"})
    try:
        run = RegistryPipeline(lambda: registry)
        return await run(document, profile, on_progress, focus=focus)
    finally:
        await aclose_registry(registry)


async def demo_review(
    keys: Mapping[str, str],
    document: Document,
    profile: Profile,
    focus: str | None,
    on_progress: ProgressCallback,
) -> Report:
    """Placeholder findings, no network calls (``SECONDREAD_FAKE=1``)."""
    from secondread.mcp_local.demo import demo_pipeline

    return await demo_pipeline(delay=1.0)(document, profile, on_progress, focus=focus)


def create_app(
    review: Review | None = None,
    fetcher: Fetcher | None = None,
    jobs: JobStore | None = None,
    max_words: int = DEFAULT_MAX_WORDS,
) -> Starlette:
    """Build the web app. The arguments replace the real parts in tests."""
    run = review or (demo_review if fake_mode() else review_with_keys)
    pages = fetcher or HttpFetcher()
    store = jobs or JobStore()

    async def load(
        text: str, url: str, upload: tuple[str, bytes] | None, on_progress: ProgressCallback
    ) -> Document:
        if upload is not None:
            on_progress(ProgressEvent(step=ProgressStep.QUEUED, message="Reading file", percent=0))
            document = Document.from_text(await read_upload(*upload))
        elif url:
            on_progress(ProgressEvent(step=ProgressStep.QUEUED, message="Opening link", percent=0))
            page = await pages.fetch(url)
            if not page.text.strip():
                raise BadRequest("That page has no readable text. Paste the text instead.")
            document = Document.from_text(page.text, source_url=page.final_url or url)
        else:
            document = Document.from_text(text)
        if document.word_count > max_words:
            raise DocumentTooLong(
                f"This draft has {document.word_count:,} words. The limit is {max_words:,}. "
                "Review one part at a time."
            )
        return document

    async def start(request: Request) -> Response:
        keys = _keys(request)
        store.check_room(keys["ANTHROPIC_API_KEY"])
        async with request.form(max_files=1, max_fields=10, max_part_size=MAX_TEXT_BYTES) as form:
            text, url, focus = _field(form, "text"), _field(form, "url"), _field(form, "focus")
            sent = form.get("file")
            upload = (
                (sent.filename or "", await sent.read()) if isinstance(sent, UploadFile) else None
            )
            chosen = _field(form, "profile") or Profile.AUTO.value
        if sum((bool(text), bool(url), upload is not None)) != 1:
            raise BadRequest("Paste some text, choose a file or give a link.")
        if len(url) > MAX_URL_CHARS:
            raise BadRequest("That link is too long.")
        if len(focus) > MAX_FOCUS_CHARS:
            raise BadRequest(f"Keep the note under {MAX_FOCUS_CHARS:,} characters.")
        try:
            profile = Profile(chosen)
        except ValueError:
            raise BadRequest("Unknown type of draft.") from None

        async def work(on_progress: ProgressCallback) -> Rendered:
            document = await load(text, url, upload, on_progress)
            log.info("review started: %d words, profile=%s", document.word_count, profile.value)
            report = await run(keys, document, profile, focus or None, on_progress)
            same = document if report.document_id == document.id else None
            return Rendered(
                html=render_fragment(report, document), markdown=render_markdown(report, same)
            )

        return JSONResponse({"id": store.start(keys["ANTHROPIC_API_KEY"], work)}, status_code=202)

    async def status(request: Request) -> Response:
        job = store.get(_job_id(request))
        if job is None:
            return JSONResponse(
                {"error": "This review is no longer here. Start it again."}, status_code=404
            )
        body: dict[str, object] = {"state": job.state}
        if job.result is not None:
            body |= {"html": job.result.html, "markdown": job.result.markdown}
        elif job.state == "failed":
            body["error"] = job.error
        else:
            body |= {"percent": round(job.percent), "message": job.message}
        return JSONResponse(body)

    async def forget(request: Request) -> Response:
        store.forget(_job_id(request))
        return Response(status_code=204)

    async def busy(request: Request) -> Response:
        return JSONResponse({"busy": store.busy})

    async def refused(request: Request, exc: Exception) -> Response:
        code = 413 if isinstance(exc, _TooLarge) else 400
        return JSONResponse({"error": web_message(exc)}, status_code=code)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        yield
        await store.aclose()

    return Starlette(
        routes=[
            Route("/api/review", start, methods=["POST"]),
            Route("/api/review", status, methods=["GET"]),
            Route("/api/review", forget, methods=["DELETE"]),
            Route("/api/busy", busy, methods=["GET"]),
            Mount("/", StaticFiles(directory=STATIC, html=True)),
        ],
        middleware=[Middleware(_Guard)],
        exception_handlers={SecondReadError: refused},
        lifespan=lifespan,
    )


def _job_id(request: Request) -> str:
    return request.headers.get("x-review-id", "").strip()
