"""The web app over HTTP, on fakes: no network and no provider calls."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from secondread.agents.factcheck import research
from secondread.contracts import (
    AuthError,
    BlockedURLError,
    Document,
    Evidence,
    FetchedPage,
    Profile,
    ProgressCallback,
    ProgressEvent,
    Report,
)
from secondread.mcp_local.wiring import RegistryPipeline
from secondread.report import build_view
from secondread.testing.fakes import OPINION_DOC, FakeFetcher, empty_report
from secondread.testing.samples import SHORT_DOC, sample_report
from secondread.web import create_app, server
from secondread.web.jobs import JobStore
from secondread.web.render import (
    STOCK_LEADS,
    STOCK_SUGGESTIONS,
    first_point,
    render_fragment,
    summarize,
)

DOCUMENTS = Path(__file__).parent.parent / "documents" / "fixtures"
KEY = "sk-ant-ZEBRA-7741"
KEYS = {"X-Anthropic-Key": KEY, "X-Tavily-Key": "tvly-QUOKKA-99"}
DRAFT = "Mjällby won the league in 2025. CONFIDENTIAL-WOMBAT."


def report_on(document: Document) -> Report:
    return empty_report().model_copy(update={"document_id": document.id})


class Review:
    """Stands in for the pipeline and records what it was given."""

    def __init__(self, error: Exception | None = None, hold: bool = False) -> None:
        self.error, self.hold = error, hold
        self.keys: Mapping[str, str] = {}
        self.document: Document | None = None
        self.profile: Profile | None = None
        self.focus: str | None = None
        self.cancelled = False

    async def __call__(
        self,
        keys: Mapping[str, str],
        document: Document,
        profile: Profile,
        focus: str | None,
        on_progress: ProgressCallback,
    ) -> Report:
        self.keys, self.document, self.profile, self.focus = keys, document, profile, focus
        on_progress(ProgressEvent(step="reviewing", message="Fact-checking claim 1", percent=40))
        if self.hold:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        if self.error:
            raise self.error
        return report_on(document)


@pytest.fixture
def review() -> Review:
    return Review()


@pytest.fixture
def client(review: Review) -> Iterator[TestClient]:
    with TestClient(create_app(review=review, fetcher=FakeFetcher())) as c:
        yield c


def start(client: TestClient, headers: dict[str, str] = KEYS, **fields: Any) -> Any:
    files = {"file": fields.pop("file")} if "file" in fields else None
    # An empty extra part keeps the form multipart when there is no file, as in a browser.
    return client.post(
        "/api/review", headers=headers, data=fields, files=files or {"x": (None, "")}
    )


def auth(job: str) -> dict[str, str]:
    return {"X-Review-Id": job}


def wait(client: TestClient, job: str, until: str = "") -> dict[str, Any]:
    """Poll until the review ends, or its progress message is ``until``."""
    for _ in range(500):
        body: dict[str, Any] = client.get("/api/review", headers=auth(job)).json()
        if body["state"] != "running" or (until and body["message"] == until):
            return body
        time.sleep(0.02)
    raise AssertionError("the review did not finish")


def test_reviews_pasted_text_on_the_callers_keys(client: TestClient, review: Review) -> None:
    answer = start(client, text=DRAFT, profile="opinion", focus="check the years")
    assert answer.status_code == 202
    body = wait(client, answer.json()["id"])
    assert body["state"] == "done"
    assert "verdict" in body["html"]
    assert body["markdown"].startswith("# Second Read report")
    assert review.keys == {"ANTHROPIC_API_KEY": KEY, "TAVILY_API_KEY": "tvly-QUOKKA-99"}
    assert review.document is not None and review.document.text == DRAFT
    assert (review.profile, review.focus) == (Profile.OPINION, "check the years")


@pytest.mark.parametrize("name", ["article.pdf", "article.docx"])
def test_reviews_an_uploaded_file(client: TestClient, review: Review, name: str) -> None:
    answer = start(client, file=(name, (DOCUMENTS / name).read_bytes()))
    assert wait(client, answer.json()["id"])["state"] == "done"
    assert review.document is not None and review.document.word_count > 20


@pytest.mark.parametrize("name", ["draft.md", "DRAFT.MD", "draft.markdown"])
def test_a_markdown_file_is_reviewed_as_it_is(
    client: TestClient, review: Review, name: str
) -> None:
    text = f"# Mjällby\n\n- {DRAFT}\n"
    # Phones often send Markdown with no useful content type.
    sent = (name, text.encode(), "application/octet-stream")
    assert wait(client, start(client, file=sent).json()["id"])["state"] == "done"
    assert review.document is not None and review.document.text == text


def test_reviews_a_link(review: Review) -> None:
    url = "https://example.com/post"
    page = FetchedPage(url=url, final_url=url, status=200, title="Post", text=DRAFT)
    with TestClient(create_app(review=review, fetcher=FakeFetcher({url: page}))) as client:
        assert wait(client, start(client, url=url).json()["id"])["state"] == "done"
    assert review.document is not None and review.document.source_url == url


def test_a_private_address_is_refused_by_the_real_fetcher(review: Review) -> None:
    with TestClient(create_app(review=review)) as client:
        body = wait(client, start(client, url="http://169.254.169.254/latest").json()["id"])
    assert body["state"] == "failed"
    assert "Only public web pages" in body["error"]
    assert review.document is None


@pytest.mark.parametrize(
    ("name", "data", "says"),
    [
        ("locked.pdf", None, "password"),
        ("notes.exe", b"hello", "cannot be reviewed"),
        ("noextension", b"hello", "cannot be reviewed"),
        ("empty.txt", b"  ", "empty"),
        ("../../etc/passwd.txt", b"", "empty"),
        ("odd./x", b"hello", "cannot be reviewed"),
    ],
)
def test_a_file_that_cannot_be_read_says_why_without_a_server_path(
    client: TestClient, name: str, data: bytes | None, says: str
) -> None:
    content = (DOCUMENTS / name).read_bytes() if data is None else data
    body = wait(client, start(client, file=(name, content)).json()["id"])
    assert body["state"] == "failed"
    assert says in body["error"]
    assert "/" not in body["error"]


@pytest.mark.parametrize(
    ("headers", "fields", "says"),
    [
        ({}, {"text": DRAFT}, "Anthropic key"),
        ({"X-Anthropic-Key": "sk ant with spaces"}, {"text": DRAFT}, "does not look right"),
        (KEYS, {}, "Paste some text"),
        (KEYS, {"text": DRAFT, "url": "https://example.com"}, "Paste some text"),
        (KEYS, {"text": DRAFT, "profile": "poem"}, "Unknown type"),
        (KEYS, {"text": DRAFT, "focus": "x" * 1001}, "1,000 characters"),
    ],
)
def test_bad_requests_are_explained(
    client: TestClient, headers: dict[str, str], fields: dict[str, str], says: str
) -> None:
    answer = start(client, headers, **fields)
    assert answer.status_code == 400
    assert says in answer.json()["error"]


def test_the_servers_own_keys_are_never_used(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-the-hosts-own")
    assert start(client, {}, text=DRAFT).status_code == 400


async def test_the_real_pipeline_gets_only_the_callers_keys_and_no_disk_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, str] = {}

    def build(env: Mapping[str, str]) -> None:
        seen.update(env)
        raise AuthError("stop here")

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-the-hosts-own")
    monkeypatch.setattr(server, "build_registry_from_env", build)
    with pytest.raises(AuthError):
        await server.review_with_keys(
            {"ANTHROPIC_API_KEY": KEY}, Document.from_text(DRAFT), Profile.AUTO, None, print
        )
    assert seen == {
        "ANTHROPIC_API_KEY": KEY,
        "SECONDREAD_REVIEW_CACHE": "off",
        "SECONDREAD_CLAIM_REUSE": "off",
    }


def test_the_real_registry_is_built_without_caches_and_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[object] = []

    async def run(self: object, *args: object, **kwargs: object) -> Report:
        return empty_report()

    async def close(registry: Any) -> None:
        closed.append(registry)
        assert type(registry.search).__name__ == "TavilySearch"
        assert type(registry.fetcher).__name__ == "HttpFetcher"
        assert registry.agents["factcheck"].verdict_cache is None

    monkeypatch.setattr(RegistryPipeline, "__call__", run)
    monkeypatch.setattr(server, "aclose_registry", close)
    with TestClient(create_app(review=server.review_with_keys)) as client:
        assert wait(client, start(client, text=DRAFT).json()["id"])["state"] == "done"
    assert len(closed) == 1


def test_too_long_drafts_and_bodies_are_refused(review: Review) -> None:
    app = create_app(review=review, fetcher=FakeFetcher(), max_words=5)
    with TestClient(app) as client:
        body = wait(client, start(client, text="one two three four five six").json()["id"])
        assert "The limit is 5" in body["error"]
        answer = start(client, file=("big.pdf", b"x" * (server.MAX_BODY_BYTES + 1)))
        assert answer.status_code == 413
        assert "10 MB" in answer.json()["error"]


@pytest.mark.parametrize(
    ("error", "says"),
    [
        (AuthError(f"bad key {KEY}"), "keys was turned down"),
        (BlockedURLError("private"), "Only public"),
        (RuntimeError(f"{KEY} {DRAFT}"), "Something went wrong"),
    ],
)
def test_failures_and_logs_never_show_keys_or_the_draft(
    error: Exception, says: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    with TestClient(create_app(review=Review(error=error), fetcher=FakeFetcher())) as client:
        body = wait(client, start(client, text=DRAFT).json()["id"])
    assert body["state"] == "failed"
    assert says in body["error"]
    for secret in (KEY, "QUOKKA", "WOMBAT"):
        assert secret not in body["error"]
        assert secret not in caplog.text


def test_progress_then_stop() -> None:
    review = Review(hold=True)
    with TestClient(create_app(review=review, fetcher=FakeFetcher())) as client:
        job = start(client, text=DRAFT).json()["id"]
        body = wait(client, job, until="Fact-checking claim 1")
        assert body == {"state": "running", "percent": 40, "message": "Fact-checking claim 1"}
        assert client.delete("/api/review", headers=auth(job)).status_code == 204
        assert client.get("/api/review", headers=auth(job)).status_code == 404
    assert review.cancelled


def test_one_key_cannot_fill_the_server() -> None:
    app = create_app(
        review=Review(hold=True),
        fetcher=FakeFetcher(),
        jobs=JobStore(max_running=3, max_running_per_key=2),
    )
    other = {"X-Anthropic-Key": "sk-ant-someone-else"}
    with TestClient(app) as client:
        assert [start(client, text=DRAFT).status_code for _ in range(3)] == [202, 202, 400]
        assert start(client, other, text=DRAFT).status_code == 202
        full = start(client, {"X-Anthropic-Key": "sk-ant-a-third"}, text=DRAFT)
        assert "Too many reviews" in full.json()["error"]


def test_a_finished_report_is_forgotten() -> None:
    app = create_app(review=Review(), fetcher=FakeFetcher(), jobs=JobStore(keep_seconds=0.2))
    with TestClient(app) as client:
        job = start(client, text=DRAFT).json()["id"]
        assert wait(client, job)["state"] == "done"
        time.sleep(0.4)
        assert client.get("/api/review", headers=auth(job)).status_code == 404


def test_an_unknown_id_finds_nothing(client: TestClient) -> None:
    assert client.get("/api/review").status_code == 404
    assert client.get("/api/review", headers=auth("guess")).status_code == 404


def test_text_from_the_draft_and_the_web_is_escaped() -> None:
    attack = "<img src=x onerror=alert(1)>"

    async def review(
        keys: Mapping[str, str],
        document: Document,
        profile: Profile,
        focus: str | None,
        on_progress: ProgressCallback,
    ) -> Report:
        return hostile_report(document, attack)

    with TestClient(create_app(review=review, fetcher=FakeFetcher())) as client:
        html = wait(client, start(client, text=f"{attack} is a claim.").json()["id"])["html"]
    assert "<img" not in html
    assert "javascript:" not in html
    assert "&lt;img src=x" in html


def hostile_report(document: Document, attack: str) -> Report:
    from secondread.contracts import AgentName, Finding, Severity, Span

    evidence = Evidence(url="javascript:alert(1)", title=attack, excerpt=attack)
    finding = Finding(
        id="f1",
        agent=AgentName.COPYEDIT,
        severity=Severity.STYLE,
        span=Span(start=0, end=len(attack)),
        message=attack,
        suggestion=attack,
        evidence=[evidence],
    )
    return report_on(document).model_copy(
        update={"verdict_line": attack, "polish": [finding], "should_fix": [finding]}
    )


def test_the_page_is_served_with_a_strict_policy(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "Check a draft" in page.text
    policy = page.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "unsafe" not in policy
    for asset in ("app.js", "app.css", "ui.css", "space-grotesk.woff2", "manifest.webmanifest"):
        assert client.get(f"/{asset}").status_code == 200
    # Everything the page loads is its own: keys are typed here.
    assert not [line for line in page.text.splitlines() if "<script" in line and "http" in line]
    assert "no-store" in client.get("/api/review").headers["cache-control"]


def test_other_sites_cannot_start_a_review(client: TestClient) -> None:
    preflight = client.options("/api/review", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in preflight.headers


def test_the_summary_comes_first_and_links_to_every_detail() -> None:
    html = render_fragment(sample_report(), OPINION_DOC)
    summary, details = html.split("Details</h2>")
    assert "Not ready" in summary
    assert "Liverpool did not create the most goals" in summary
    assert "http" not in summary  # sources wait in the details
    anchors = re.findall(r'href="#([^"]+)"', summary)
    assert len(anchors) >= 6
    for anchor in anchors:
        assert details.count(f'id="{anchor}"') == 1


def test_long_sections_are_cut_in_the_summary_but_must_fix_is_not() -> None:
    report = sample_report()
    many = report.model_copy(
        update={"must_fix": report.must_fix * 3, "should_fix": report.should_fix * 5}
    )
    by_title = {s.title: s for s in summarize(build_view(many, OPINION_DOC))}
    assert (len(by_title["Must fix"].lines), by_title["Must fix"].more) == (6, 0)
    assert (len(by_title["Should fix"].lines), by_title["Should fix"].more) == (3, 2)


def test_a_clean_report_has_no_empty_details() -> None:
    clean = empty_report()
    assert "Details" not in render_fragment(clean, SHORT_DOC)


@pytest.mark.parametrize(
    ("message", "point"),
    [
        (
            "Retrieved evidence contradicts this claim. Two sources give the final total as 75 "
            "points, not 73. No source was found for the rest.",
            "Two sources give the final total as 75 points, not 73. No source was "
            "found for the rest.",
        ),
        ("Retrieved evidence contradicts this claim.", STOCK_LEADS[0]),
        (
            "The claim is an absolute. The evidence (E2, E3) does not support it at all, anywhere. "
            "Leicester is a counterexample.",
            "The claim is an absolute. The evidence does not support it at all, anywhere.",
        ),
        ("word " * 60, "word " * 35 + "word…"),
    ],
)
def test_a_summary_line_is_the_opening_without_the_stock_lead(message: str, point: str) -> None:
    assert first_point(message) == point


def test_the_stock_wording_still_matches_the_fact_checker() -> None:
    source = Path(research.__file__).read_text()
    for text in (*STOCK_LEADS, *STOCK_SUGGESTIONS):
        assert text in source


def test_a_host_can_ask_whether_it_may_sleep() -> None:
    app = create_app(review=Review(), fetcher=FakeFetcher())
    with TestClient(app) as client:
        assert client.get("/api/busy").json() == {"busy": False}
        job = start(client, text=DRAFT).json()["id"]
        wait(client, job)
        assert client.get("/api/busy").json() == {"busy": True}  # the report is waiting
        client.delete("/api/review", headers=auth(job))
        assert client.get("/api/busy").json() == {"busy": False}


def test_cloudflare_serves_the_page_with_the_same_headers() -> None:
    lines = (server.STATIC / "_headers").read_text().splitlines()
    assert lines[0] == "/*"
    assert dict(line.strip().split(": ", 1) for line in lines[1:]) == server.HEADERS
