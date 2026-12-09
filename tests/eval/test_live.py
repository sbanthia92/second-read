from pathlib import Path

import pytest

from eval import live
from secondread.contracts import MissingSetup
from secondread.registry import CLAIM_REUSE_ENV, EXTRACTION_CACHE_ENV, REVIEW_CACHE_ENV


def test_load_env_fills_only_unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    env = tmp_path / ".env"
    env.write_text("SECONDREAD_TEST_A=file\nSECONDREAD_TEST_B=file\n")
    monkeypatch.setenv("SECONDREAD_TEST_A", "process")
    monkeypatch.delenv("SECONDREAD_TEST_B", raising=False)
    live.load_env(env)
    import os

    assert os.environ["SECONDREAD_TEST_A"] == "process"
    assert os.environ["SECONDREAD_TEST_B"] == "file"
    monkeypatch.delenv("SECONDREAD_TEST_B")


def test_live_pipeline_without_keys_raises_missing_setup(monkeypatch: pytest.MonkeyPatch):
    for var in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "BRAVE_SEARCH_API_KEY",
        "TAVILY_API_KEY",
        "EXA_API_KEY",
        EXTRACTION_CACHE_ENV,
        CLAIM_REUSE_ENV,
        REVIEW_CACHE_ENV,
        live.FRESH_EXTRACTION_ENV,
    ):
        monkeypatch.setenv(var, "")  # also restores the eval defaults set below
    monkeypatch.setattr(live, "ENV_FILE", Path("/nonexistent/.env"))
    monkeypatch.setattr(live, "load_env", lambda path=None: None)
    with pytest.raises(MissingSetup):
        live.LivePipeline().registry()


def test_eval_defaults_turn_the_extraction_cache_on():
    env: dict[str, str] = {}
    live.apply_eval_defaults(env)
    assert env[EXTRACTION_CACHE_ENV] == str(live.EVAL_EXTRACTION_CACHE)
    assert env[CLAIM_REUSE_ENV] == "off"
    assert env[REVIEW_CACHE_ENV] == "off"
    assert "results" in live.EVAL_EXTRACTION_CACHE.parts  # gitignored


def test_eval_defaults_keep_explicit_settings():
    env = {
        EXTRACTION_CACHE_ENV: "/somewhere",
        CLAIM_REUSE_ENV: "/claims",
        REVIEW_CACHE_ENV: "/review",
    }
    live.apply_eval_defaults(env)
    assert env == {
        EXTRACTION_CACHE_ENV: "/somewhere",
        CLAIM_REUSE_ENV: "/claims",
        REVIEW_CACHE_ENV: "/review",
    }


def test_fresh_extraction_turns_both_caches_off():
    env = {live.FRESH_EXTRACTION_ENV: "1", EXTRACTION_CACHE_ENV: "/somewhere"}
    live.apply_eval_defaults(env)
    assert env[EXTRACTION_CACHE_ENV] == "off"
    assert env[CLAIM_REUSE_ENV] == "off"
    assert env[REVIEW_CACHE_ENV] == "off"


def test_run_fresh_extraction_flag(monkeypatch: pytest.MonkeyPatch):
    from eval.cli import build_parser, cmd_run

    monkeypatch.setenv(live.FRESH_EXTRACTION_ENV, "")
    args = build_parser().parse_args(["run", "-p", "oracle", "--docs", "01", "--no-save"])
    assert args.fresh_extraction is False
    args = build_parser().parse_args(
        ["run", "-p", "oracle", "--docs", "01", "--no-save", "--fresh-extraction"]
    )
    assert args.fresh_extraction is True

    class Stop(Exception):
        pass

    def stop(*args: object, **kwargs: object) -> None:
        raise Stop

    monkeypatch.setattr("eval.cli.load_dataset", stop)
    with pytest.raises(Stop):  # the flag is applied before anything else runs
        cmd_run(args)
    import os

    assert os.environ[live.FRESH_EXTRACTION_ENV] == "1"
