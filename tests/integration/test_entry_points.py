"""The CLI, the MCP tool and the built wheel, end to end (tests 11, 12, 14 of issue #51)."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from mcp import Client
from mcp.types import TextContent

from secondread.cli import run
from secondread.contracts import Document, Profile, ProgressCallback, Report, Verdict
from secondread.mcp_local import TOOL_NAME, create_server
from secondread.pipeline import run_review
from secondread.registry import aclose_registry, build_registry_from_env
from tests.integration import fixtures as fx
from tests.integration.helpers import (
    ANTHROPIC_KEY,
    BUDGET,
    COST,
    REPO_ROOT,
    TAVILY_KEY,
    describe,
    entries_in,
    require,
    review_env,
)

pytestmark = pytest.mark.integration


def _verified(doc: Document, report: Report) -> bool:
    return any(
        e.verdict is Verdict.VERIFIED and e.verdict_evidence
        for e in entries_in(report, doc, fx.TRUE_CLAIM)
    )


def test_11_cli_review_runs_end_to_end(tmp_path: Path) -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY))
    draft = tmp_path / "draft.md"
    draft.write_text(fx.TRUE_CLAIM, encoding="utf-8")
    out, err = io.StringIO(), io.StringIO()
    code = run(
        ["review", str(draft), "--profile", "opinion", "--json", "--no-env-file"],
        environ=env,
        stdout=out,
        stderr=err,
    )
    assert code == 0, err.getvalue()
    report = Report.model_validate_json(out.getvalue())
    COST.record("CLI", report.usage)
    assert "[100%] done" in err.getvalue()
    assert _verified(Document.from_text(fx.TRUE_CLAIM), report), describe(report)


async def test_12_mcp_tool_returns_a_review() -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY))
    reports: list[Report] = []

    async def runner(
        doc: Document,
        profile: Profile,
        on_progress: ProgressCallback,
        *,
        focus: str | None = None,
        use_cache: bool = True,
    ) -> Report:
        registry = build_registry_from_env(env)
        try:
            report = await run_review(
                doc, profile, on_progress, registry=registry, budget=BUDGET, focus=focus
            )
        finally:
            await aclose_registry(registry)
        reports.append(report)
        return report

    server = create_server(pipeline=runner)
    async with Client(server, mode="legacy") as client:
        result = await client.call_tool(TOOL_NAME, {"content": fx.TRUE_CLAIM, "profile": "opinion"})
    for report in reports:
        COST.record("MCP tool", report.usage)
    assert not result.is_error
    [block] = result.content
    assert isinstance(block, TextContent)
    assert block.text.startswith("# Second Read report")
    [report] = reports
    assert _verified(Document.from_text(fx.TRUE_CLAIM), report), describe(report)


def test_14_built_wheel_installs_and_verifies_a_true_claim(tmp_path: Path) -> None:
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY))
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("integration test 14 needs uv on PATH")
    dist, venv = tmp_path / "dist", tmp_path / "venv"
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(dist)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    [wheel] = dist.glob("second_read-*.whl")
    subprocess.run([uv, "venv", "--python", "3.12", str(venv)], check=True, capture_output=True)
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(
        [uv, "pip", "install", "--python", str(python), str(wheel)],
        check=True,
        capture_output=True,
    )
    draft = tmp_path / "draft.md"
    draft.write_text(fx.TRUE_CLAIM, encoding="utf-8")
    # Run from tmp_path so the checkout's package cannot shadow the wheel.
    done = subprocess.run(
        [
            str(python),
            "-m",
            "secondread.cli",
            "review",
            str(draft),
            "--profile",
            "opinion",
            "--json",
            "--no-env-file",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    report = Report.model_validate_json(done.stdout)
    COST.record("built wheel", report.usage)
    assert _verified(Document.from_text(fx.TRUE_CLAIM), report), describe(report)
