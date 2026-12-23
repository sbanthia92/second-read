"""The Claude Code plugin in plugin/ must stay in step with the package."""

import json
import re
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "plugin"
KEY_OPTIONS = ("anthropic_api_key", "tavily_api_key")


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def _manifest() -> dict[str, Any]:
    manifest: dict[str, Any] = _json(PLUGIN / ".claude-plugin" / "plugin.json")
    return manifest


def _server() -> dict[str, Any]:
    server: dict[str, Any] = _json(PLUGIN / ".mcp.json")["mcpServers"]["second-read"]
    return server


def test_plugin_version_matches_package_and_pin() -> None:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert _manifest()["version"] == version
    assert _server()["command"] == "uvx"
    assert _server()["args"] == [f"second-read=={version}"]


BINARY_SUFFIXES = {".png", ".pyc"}


def test_every_user_config_reference_is_declared() -> None:
    declared = set(_manifest()["userConfig"])
    texts = [
        p.read_text() for p in PLUGIN.rglob("*") if p.is_file() and p.suffix not in BINARY_SUFFIXES
    ]
    used = {m for text in texts for m in re.findall(r"\$\{user_config\.(\w+)\}", text)}
    assert used, "the plugin should pass its keys through ${user_config.*}"
    assert used <= declared


def test_keys_are_sensitive_and_only_anthropic_is_required() -> None:
    options = _manifest()["userConfig"]
    for name in KEY_OPTIONS:
        assert options[name]["sensitive"] is True
    assert options["anthropic_api_key"]["required"] is True
    assert not options["tavily_api_key"].get("required", False)
    assert options["tavily_api_key"]["default"] == ""


def test_plugin_readme_has_prose() -> None:
    text = (PLUGIN / "README.md").read_text()
    prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    assert len(prose.split()) >= 40


def test_marketplace_lists_the_plugin() -> None:
    marketplace = _json(ROOT / ".claude-plugin" / "marketplace.json")
    [entry] = marketplace["plugins"]
    assert entry["name"] == _manifest()["name"] == "second-read"
    assert entry["source"] == "./plugin"


def test_icon_is_a_square_png_for_the_plugin_directory() -> None:
    icon = PLUGIN / _manifest()["icon"]
    data = icon.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    assert width == height
    assert 512 <= width <= 2048
    assert len(data) < 2 * 1024 * 1024
