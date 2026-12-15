"""Offline checks of the acceptance suite's own scoring (no keys, no network).

The oracle pipeline catches every planted error, so both checkers must pass
its report; an empty report must fail on every planted error; a report that
calls a true fact wrong must be flagged.
"""

from __future__ import annotations

from eval.dataset import DefectType
from eval.fake_pipeline import FakeAgentPipeline, OracleAgents, builtin_pipelines
from secondread.contracts import Report
from secondread.report import render_markdown
from tests.acceptance.test_published import (
    ARTICLE,
    PLUGIN_MCP,
    PLUGIN_OPTIONS,
    check_markdown,
    check_report,
    plugin_server,
)


async def _report(pipeline: FakeAgentPipeline) -> Report:
    return await pipeline(ARTICLE.document, ARTICLE.profile, lambda _event: None)


def test_article_plants_errors_and_true_facts() -> None:
    assert len(ARTICLE.of_type(DefectType.WRONG_FACT)) == 4
    assert ARTICLE.of_type(DefectType.GRAMMAR)
    assert ARTICLE.of_type(DefectType.TRUE_FACT)


async def test_a_report_that_catches_everything_passes() -> None:
    report = await _report(builtin_pipelines([ARTICLE])["oracle"])
    assert check_report(ARTICLE, report) == []
    assert check_markdown(render_markdown(report, ARTICLE.document)) == []


async def test_an_empty_report_fails_on_every_planted_error() -> None:
    report = await _report(builtin_pipelines([ARTICLE])["empty"])
    expected = len(ARTICLE.of_type(DefectType.WRONG_FACT, DefectType.GRAMMAR))
    assert len(check_report(ARTICLE, report)) == expected
    assert len(check_markdown(render_markdown(report, ARTICLE.document))) == expected


async def test_a_true_fact_called_wrong_is_flagged() -> None:
    pipeline = FakeAgentPipeline(OracleAgents([ARTICLE], false_alarms=1))
    report = await _report(pipeline)
    assert any("called wrong" in p for p in check_report(ARTICLE, report))
    markdown = render_markdown(report, ARTICLE.document)
    assert any("called wrong" in p for p in check_markdown(markdown))


def test_plugin_server_gets_the_keys_where_claude_code_puts_them() -> None:
    env = {"ANTHROPIC_API_KEY": "a-key", "TAVILY_API_KEY": "t-key", "PATH": "/bin"}
    params = plugin_server(env)
    assert params.command == "uv"
    assert params.args[-1] == str(PLUGIN_MCP.parent / "server.py")
    assert "${CLAUDE_PLUGIN_ROOT}" not in " ".join(params.args)
    assert params.env is not None
    assert params.env["ANTHROPIC_API_KEY"] == "a-key"
    assert params.env["TAVILY_API_KEY"] == "t-key"
    assert set(PLUGIN_OPTIONS.values()) == {"ANTHROPIC_API_KEY", "TAVILY_API_KEY"}
