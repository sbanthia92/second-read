"""Shared pytest configuration.

Tests marked ``@pytest.mark.live`` or ``@pytest.mark.integration`` are
deselected by default (see ``pyproject.toml``); run them with
``uv run pytest -m live`` or ``uv run pytest -m integration tests/integration``.
"""
