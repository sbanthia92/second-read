"""Integration suite hooks: print and save the run's API cost at the end.

Run the suite with ``uv run pytest -m integration tests/integration``. Every
test skips when the keys it needs are missing.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.integration.helpers import COST, COST_FILE_ENV


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    if not COST.entries:
        return
    terminalreporter.section("integration API cost")
    for line in COST.lines():
        terminalreporter.write_line(line)
    target = os.environ.get(COST_FILE_ENV, "").strip()
    if target:
        Path(target).write_text(COST.to_json() + "\n", encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(COST.markdown())
