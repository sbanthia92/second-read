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


ROOT_VAR = "${CLAUDE_PLUGIN_ROOT}"
# The form the plugin directory asks for: uv runs a script in the plugin from
# the committed lockfile, never a bare PyPI version (which it can't verify).
UV_RUN_ARGS = [
    "run",
    "--directory",
    ROOT_VAR,
    "--project",
    ROOT_VAR,
    "--frozen",
    "--isolated",
    "--no-dev",
    "--no-build",
    "--no-config",
    "--no-python-downloads",
    f"{ROOT_VAR}/server.py",
]


def _version() -> str:
    version: str = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    return version


def _plugin_version() -> str:
    version: str = _manifest()["version"]
    return version


def _as_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def test_plugin_pins_a_published_release() -> None:
    # The plugin can only lock a release once it is on PyPI, so it may trail
    # the package by one release between publishing and the follow-up commit.
    version = _plugin_version()
    assert _as_tuple(version) <= _as_tuple(_version())
    assert _server()["command"] == "uv"
    assert _server()["args"] == UV_RUN_ARGS
    project = tomllib.loads((PLUGIN / "pyproject.toml").read_text())["project"]
    assert project["version"] == version
    assert project["dependencies"] == [f"second-read=={version}"]


def test_plugin_lockfile_pins_the_release_from_pypi_wheels() -> None:
    lock = tomllib.loads((PLUGIN / "uv.lock").read_text())
    packages = {p["name"]: p for p in lock["package"]}
    assert packages["second-read"]["version"] == _plugin_version()
    for name, package in packages.items():
        if name == "second-read-plugin":
            continue  # the plugin's own (virtual) project
        assert package["source"] == {"registry": "https://pypi.org/simple"}, name
        assert package.get("wheels"), f"{name} has no wheel on PyPI"


def test_plugin_project_has_no_build_or_tool_tables() -> None:
    project = tomllib.loads((PLUGIN / "pyproject.toml").read_text())
    assert set(project) == {"project"}
    assert "dynamic" not in project["project"]
    assert (PLUGIN / "server.py").is_file()


BINARY_SUFFIXES = {".png"}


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
