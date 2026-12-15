"""Acceptance: the published package catches every planted error in an article.

``channel-tunnel.md`` is a short op-ed with four planted wrong facts, one
grammar error and two true facts; ``channel-tunnel.json`` is its answer key in
the evaluation's format (``eval/README.md``). Each test reviews it through one
install path a user would take, with the real providers and the product's
default models:

- the command line, ``uvx --from second-read==X secondread review --json``;
- the MCP server, ``uvx second-read==X`` over stdio, as Claude Desktop and
  ``claude mcp add`` run it;
- the plugin's own server entry, ``plugin/.mcp.json``, with the keys put where
  Claude Code puts them.

Each test asserts that every planted wrong fact is a factual-error finding,
the grammar error gets a copy edit, and no true fact is called wrong. The CLI
test scores the JSON report with the evaluation's matching rules; the MCP tests
read the markdown report the user sees.

The tests install from PyPI, so they test a release once it is published:
``X`` is the version in ``pyproject.toml`` unless ``SECONDREAD_ACCEPTANCE_SPEC``
names another requirement (``second-read==0.1.12``, or a path to a wheel). The
plugin test always runs the version the plugin pins.

They are skipped by default and need ``ANTHROPIC_API_KEY``, ``TAVILY_API_KEY``
and ``uv``. A run is three reviews of a 140-word article, about $1 on the
Anthropic key plus about 40 Tavily searches:

    uv run pytest -m acceptance tests/acceptance -rs
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tomllib
from collections.abc import Mapping
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent

from eval.dataset import DefectType, SeededDefect, SeededDocument, load_document
from eval.items import report_items
from eval.metrics import item_matches
from secondread.contracts import Report, Severity
from tests.integration.helpers import (
    ANTHROPIC_KEY,
    COST,
    REPO_ROOT,
    STRONG_MODEL_ENV,
    TAVILY_KEY,
    describe,
    require,
    review_env,
)

pytestmark = pytest.mark.acceptance

HERE = Path(__file__).parent
ARTICLE = load_document(HERE / "channel-tunnel.json")
SPEC_ENV = "SECONDREAD_ACCEPTANCE_SPEC"
REVIEW_TIMEOUT = 900  # seconds; a review stops itself at 600
PLUGIN_MCP = REPO_ROOT / "plugin" / ".mcp.json"
USER_CONFIG_REF = re.compile(r"\$\{user_config\.(\w+)\}")
PLUGIN_OPTIONS = {"anthropic_api_key": ANTHROPIC_KEY, "tavily_api_key": TAVILY_KEY}


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def package_spec() -> str:
    spec = os.environ.get(SPEC_ENV, "").strip()
    if spec:
        return spec
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return f"second-read=={project['project']['version']}"


def acceptance_env() -> dict[str, str]:
    """Real keys, product defaults, and no caches (each review starts afresh)."""
    if shutil.which("uvx") is None:
        pytest.skip("acceptance tests need uv (uvx) on PATH")
    env = review_env(require(ANTHROPIC_KEY, TAVILY_KEY), **{STRONG_MODEL_ENV: None})
    return {k: v for k, v in env.items() if k != "SECONDREAD_ENV_FILE"}


def plugin_server(env: Mapping[str, str]) -> StdioServerParameters:
    """``plugin/.mcp.json``'s server, with ``${user_config.*}`` filled from ``env``.

    Claude Code fills those references from the keys the user entered on
    install; here they come from the test's environment.
    """
    config = json.loads(PLUGIN_MCP.read_text(encoding="utf-8"))
    [server] = config["mcpServers"].values()

    def fill(value: str) -> str:
        value = value.replace("${CLAUDE_PLUGIN_ROOT}", str(PLUGIN_MCP.parent))
        return USER_CONFIG_REF.sub(lambda m: env.get(PLUGIN_OPTIONS[m.group(1)], ""), value)

    server_env = dict(env)
    server_env.update({k: fill(v) for k, v in server.get("env", {}).items()})
    return StdioServerParameters(
        command=server["command"], args=[fill(a) for a in server.get("args", [])], env=server_env
    )


async def review_over_mcp(params: StdioServerParameters, cwd: Path) -> str:
    params.cwd = cwd  # no .env from the checkout
    async with (
        stdio_client(params) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        result = await session.call_tool(
            "review_document",
            {"content": ARTICLE.text, "profile": ARTICLE.profile.value},
            read_timeout_seconds=REVIEW_TIMEOUT,
        )
    assert isinstance(result, CallToolResult), result
    [block] = result.content
    assert isinstance(block, TextContent)
    assert not result.is_error, block.text
    return block.text


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def planted(*types: DefectType) -> list[SeededDefect]:
    return ARTICLE.of_type(*types)


def check_report(doc: SeededDocument, report: Report) -> list[str]:
    """Misses and false alarms in a JSON report, by the evaluation's rules."""
    items = report_items(report)
    problems = [
        f"{d.id} not caught: {d.quote!r}"
        for d in doc.of_type(DefectType.WRONG_FACT, DefectType.GRAMMAR)
        if not any(item_matches(item, d) for item in items)
    ]
    for fact in doc.of_type(DefectType.TRUE_FACT):
        for finding in report.must_fix:
            on_fact = finding.span is not None and finding.span.overlaps(fact.located)
            if finding.severity is Severity.FACTUAL_ERROR and on_fact:
                problems.append(f"{fact.id} called wrong: {fact.quote!r}")
    return problems


_MD_ESCAPE = re.compile(r"\\(.)")


def _sections(markdown: str) -> dict[str, str]:
    parts = re.split(r"^## ", markdown, flags=re.MULTILINE)
    return {p.split("\n", 1)[0].strip(): p for p in parts[1:]}


def _blocks(section: str) -> list[str]:
    return re.split(r"^### ", section, flags=re.MULTILINE)[1:]


def _quoted(block: str) -> str:
    lines = [ln[2:] for ln in block.splitlines() if ln.startswith("> ")]
    return _MD_ESCAPE.sub(r"\1", " ".join(lines))


def check_markdown(markdown: str) -> list[str]:
    """Misses and false alarms in the markdown report a user sees."""
    sections = _sections(markdown)
    errors = [
        _quoted(b) for b in _blocks(sections.get("Must fix", "")) if "Factual error" in b[:60]
    ]
    polish = _MD_ESCAPE.sub(r"\1", sections.get("Polish", ""))
    problems = [
        f"{d.id} not a factual error: {d.quote!r}"
        for d in planted(DefectType.WRONG_FACT)
        if not any(d.quote in quote for quote in errors)
    ]
    problems += [
        f"{d.id} no copy edit: {d.quote!r}"
        for d in planted(DefectType.GRAMMAR)
        if d.quote not in polish
    ]
    problems += [
        f"{d.id} called wrong: {d.quote!r}"
        for d in planted(DefectType.TRUE_FACT)
        if any(d.quote in quote for quote in errors)
    ]
    return problems


_COST = re.compile(r"Model cost: \$([0-9.]+)")
MARKDOWN_COSTS: list[str] = []
"""``label: $cost`` per MCP review, printed at the end by ``conftest.py``."""


def log_markdown_cost(label: str, markdown: str) -> None:
    found = _COST.search(markdown)
    MARKDOWN_COSTS.append(f"{label}: ${found.group(1) if found else '?'} model cost")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_cli_from_pypi_flags_every_planted_error(tmp_path: Path) -> None:
    env = acceptance_env()
    draft = tmp_path / "channel-tunnel.md"
    draft.write_text(ARTICLE.text, encoding="utf-8")
    args = ["uvx", "--from", package_spec(), "secondread", "review", str(draft)]
    args += ["--profile", ARTICLE.profile.value, "--json", "--no-env-file"]
    done = subprocess.run(
        args, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=REVIEW_TIMEOUT
    )
    assert done.returncode == 0, done.stderr[-2000:]
    report = Report.model_validate_json(done.stdout)
    COST.record("acceptance CLI", report.usage)
    problems = check_report(ARTICLE, report)
    assert not problems, "\n".join(problems) + "\n\n" + describe(report)


async def test_mcp_server_from_pypi_flags_every_planted_error(tmp_path: Path) -> None:
    env = acceptance_env()
    params = StdioServerParameters(command="uvx", args=[package_spec()], env=env)
    markdown = await review_over_mcp(params, tmp_path)
    log_markdown_cost("acceptance MCP", markdown)
    problems = check_markdown(markdown)
    assert not problems, "\n".join(problems) + "\n\n" + markdown


async def test_plugin_server_flags_every_planted_error(tmp_path: Path) -> None:
    env = acceptance_env()
    markdown = await review_over_mcp(plugin_server(env), tmp_path)
    log_markdown_cost("acceptance plugin", markdown)
    problems = check_markdown(markdown)
    assert not problems, "\n".join(problems) + "\n\n" + markdown
