"""Acceptance suite hooks: print each review's model cost at the end."""

from __future__ import annotations

import pytest

from tests.acceptance.test_published import MARKDOWN_COSTS
from tests.integration.helpers import COST


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    if not COST.entries and not MARKDOWN_COSTS:
        return
    lines = (COST.lines() if COST.entries else []) + MARKDOWN_COSTS
    terminalreporter.section("acceptance API cost")
    for line in lines:
        terminalreporter.write_line(line)
