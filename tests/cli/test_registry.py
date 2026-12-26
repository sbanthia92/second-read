"""Real wiring from the environment: provider choice, errors, no key leaks."""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path

import pytest

from secondread.agents.copyedit import CopyEditAgent
from secondread.agents.devils_advocate import DevilsAdvocateAgent
from secondread.agents.extractor import ExtractorAgent
from secondread.agents.factcheck import FactCheckAgent
from secondread.agents.originality import OriginalityAgent
from secondread.agents.structure import StructureAgent
from secondread.contracts import AgentName, MissingSetup, ModelTier
from secondread.mcp_local.wiring import load_registry_builder
from secondread.orchestrator import AgentRegistry
from secondread.providers.cache import CachingFetcher, CachingSearchClient
from secondread.providers.fetch import HttpFetcher
from secondread.providers.llm import AnthropicLLM, OpenAILLM
from secondread.providers.search import PROVIDERS, AnthropicSearch, TavilySearch
from secondread.registry import (
    CHEAP_PROMPTS_ALLOWED,
    CHEAP_PROMPTS_DEFAULT,
    SEARCH_KEY_VARS,
    aclose_registry,
    build_registry,
    build_registry_from_env,
    default_agents,
    resolve_env_config,
)
from secondread.testing.fakes import FakeFetcher, FakeLLM, FakeSearch

ANTHROPIC_KEY = "sk-ant-SECRET-anthropic-1234"
OPENAI_KEY = "sk-SECRET-openai-5678"
BRAVE_KEY = "brave-SECRET-9999"
TAVILY_KEY = "tvly-SECRET-0000"
EXA_KEY = "exa-SECRET-4242"
ALL_KEYS = [ANTHROPIC_KEY, OPENAI_KEY, BRAVE_KEY, TAVILY_KEY, EXA_KEY]

SIX = {
    AgentName.EXTRACTOR,
    AgentName.FACTCHECK,
    AgentName.DEVILS_ADVOCATE,
    AgentName.COPYEDIT,
    AgentName.STRUCTURE,
    AgentName.ORIGINALITY,
}


def _assert_no_keys(text: str) -> None:
    for key in ALL_KEYS:
        assert key not in text


async def _build(env: dict[str, str]) -> AgentRegistry:
    return build_registry_from_env(env)


async def test_anthropic_and_tavily_by_default(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    env = {
        "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
        "OPENAI_API_KEY": OPENAI_KEY,
        "TAVILY_API_KEY": TAVILY_KEY,
    }
    registry = await _build(env)
    try:
        assert isinstance(registry.llm, AnthropicLLM)
        assert isinstance(registry.search, TavilySearch)
        assert isinstance(registry.fetcher, HttpFetcher)
        assert set(registry.agents) == SIX
        assert isinstance(registry.get(AgentName.EXTRACTOR), ExtractorAgent)
        assert isinstance(registry.get(AgentName.FACTCHECK), FactCheckAgent)
        assert isinstance(registry.get(AgentName.DEVILS_ADVOCATE), DevilsAdvocateAgent)
        assert isinstance(registry.get(AgentName.COPYEDIT), CopyEditAgent)
        assert isinstance(registry.get(AgentName.STRUCTURE), StructureAgent)
        assert isinstance(registry.get(AgentName.ORIGINALITY), OriginalityAgent)
        _assert_no_keys(repr(registry))
        _assert_no_keys(str(registry))
        _assert_no_keys(caplog.text)
    finally:
        await aclose_registry(registry)


def test_unverified_llm_provider_is_not_accepted() -> None:
    message = _missing({"OPENAI_API_KEY": OPENAI_KEY, "TAVILY_API_KEY": TAVILY_KEY})
    assert "set ANTHROPIC_API_KEY" in message
    assert "OPENAI" not in message


async def test_explicit_provider_overrides() -> None:
    env = {
        "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
        "OPENAI_API_KEY": OPENAI_KEY,
        "TAVILY_API_KEY": TAVILY_KEY,
        "SECONDREAD_LLM_PROVIDER": " Anthropic ",
        "SECONDREAD_SEARCH_PROVIDER": " Tavily ",
    }
    registry = await _build(env)
    try:
        assert isinstance(registry.llm, AnthropicLLM)
        assert isinstance(registry.search, TavilySearch)
    finally:
        await aclose_registry(registry)


async def test_model_overrides() -> None:
    env = {
        "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
        "TAVILY_API_KEY": TAVILY_KEY,
        "SECONDREAD_MODEL_CHEAP": "claude-tiny",
        "SECONDREAD_MODEL_STRONG": "claude-huge",
    }
    registry = await _build(env)
    try:
        assert isinstance(registry.llm, AnthropicLLM)
        assert registry.llm.model_for(ModelTier.CHEAP) == "claude-tiny"
        assert registry.llm.model_for(ModelTier.STRONG) == "claude-huge"
        assert registry.llm.model_for(ModelTier.MID)  # default kept
    finally:
        await aclose_registry(registry)


def test_config_repr_hides_keys() -> None:
    config = resolve_env_config({"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY})
    assert config.llm_provider == "anthropic"
    assert config.search_provider == "tavily"
    _assert_no_keys(repr(config))


def _missing(env: dict[str, str]) -> str:
    with pytest.raises(MissingSetup) as info:
        build_registry_from_env(env)
    message = str(info.value)
    _assert_no_keys(message)
    return message


def test_missing_everything_names_all_variables() -> None:
    message = _missing({})
    for var in [
        "ANTHROPIC_API_KEY",
        "TAVILY_API_KEY",
    ]:
        assert var in message
    # Providers not yet verified live are not offered.
    assert "BRAVE" not in message and "EXA" not in message and "OPENAI" not in message


def test_unverified_search_providers_are_not_accepted() -> None:
    config = resolve_env_config(
        {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "BRAVE_SEARCH_API_KEY": BRAVE_KEY}
    )
    assert config.search_provider == "anthropic"  # Brave is ignored; the fallback is used
    message = _missing(
        {
            "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
            "EXA_API_KEY": EXA_KEY,
            "SECONDREAD_SEARCH_PROVIDER": "exa",
        }
    )
    assert "SECONDREAD_SEARCH_PROVIDER must be one of: tavily, anthropic" in message


def test_missing_llm_key_only() -> None:
    message = _missing({"TAVILY_API_KEY": TAVILY_KEY, "ANTHROPIC_API_KEY": "   "})
    assert "ANTHROPIC_API_KEY" in message
    assert "search" not in message


async def test_without_a_search_key_search_falls_back_to_anthropic() -> None:
    config = resolve_env_config({"ANTHROPIC_API_KEY": ANTHROPIC_KEY})
    assert (config.search_provider, config.search_api_key) == ("anthropic", ANTHROPIC_KEY)
    registry = build_registry_from_env({"ANTHROPIC_API_KEY": ANTHROPIC_KEY})
    try:
        assert isinstance(registry.search, AnthropicSearch)
        _assert_no_keys(repr(registry.search))
    finally:
        await aclose_registry(registry)


def test_tavily_is_preferred_when_both_keys_are_set() -> None:
    env = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY}
    assert resolve_env_config(env).search_provider == "tavily"
    forced = resolve_env_config({**env, "SECONDREAD_SEARCH_PROVIDER": "anthropic"})
    assert forced.search_provider == "anthropic"


def test_unverified_llm_provider_cannot_be_requested() -> None:
    message = _missing(
        {
            "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
            "TAVILY_API_KEY": TAVILY_KEY,
            "SECONDREAD_LLM_PROVIDER": "openai",
        }
    )
    assert "SECONDREAD_LLM_PROVIDER must be one of: anthropic" in message


def test_requested_provider_without_its_key() -> None:
    message = _missing({"TAVILY_API_KEY": TAVILY_KEY, "SECONDREAD_LLM_PROVIDER": "anthropic"})
    assert "ANTHROPIC_API_KEY" in message
    assert "SECONDREAD_LLM_PROVIDER" in message


def test_unknown_provider_names() -> None:
    message = _missing(
        {
            "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
            "TAVILY_API_KEY": TAVILY_KEY,
            "SECONDREAD_SEARCH_PROVIDER": "bing",
        }
    )
    assert "SECONDREAD_SEARCH_PROVIDER" in message
    assert "tavily" in message


def test_reads_os_environ_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", *SEARCH_KEY_VARS.values()]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("SECONDREAD_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("SECONDREAD_SEARCH_PROVIDER", raising=False)
    with pytest.raises(MissingSetup):
        build_registry_from_env()
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    monkeypatch.setenv("TAVILY_API_KEY", TAVILY_KEY)
    config = resolve_env_config()
    assert (config.llm_provider, config.search_provider) == ("anthropic", "tavily")


def test_search_key_vars_match_provider_table() -> None:
    table = {name: var for name, (var, _cls) in PROVIDERS.items()}
    assert SEARCH_KEY_VARS.items() <= table.items()
    assert list(SEARCH_KEY_VARS) == ["tavily", "anthropic"]


def test_default_agents_are_six_distinct() -> None:
    assert {agent.name for agent in default_agents()} == SIX


async def test_build_registry_with_explicit_clients() -> None:
    llm, search, fetcher = FakeLLM(), FakeSearch(), FakeFetcher()
    registry = build_registry(llm=llm, search=search, fetcher=fetcher)
    assert registry.llm is llm
    assert registry.search is search
    assert registry.fetcher is fetcher
    assert set(registry.agents) == SIX
    await aclose_registry(registry)  # fakes have no aclose: no error


async def test_build_registry_with_explicit_keys() -> None:
    registry = build_registry(
        llm_provider="openai",
        llm_api_key=OPENAI_KEY,
        search_provider="tavily",
        search_api_key=TAVILY_KEY,
        fetcher=FakeFetcher(),
    )
    try:
        assert isinstance(registry.llm, OpenAILLM)
        assert isinstance(registry.search, TavilySearch)
        _assert_no_keys(repr(registry))
    finally:
        await aclose_registry(registry)


def test_build_registry_requires_clients_or_keys() -> None:
    with pytest.raises(MissingSetup):
        build_registry(search=FakeSearch(), fetcher=FakeFetcher())
    with pytest.raises(MissingSetup):
        build_registry(llm=FakeLLM(), fetcher=FakeFetcher())
    with pytest.raises(MissingSetup, match="unknown LLM provider"):
        build_registry(
            llm_provider="mistral", llm_api_key="x", search=FakeSearch(), fetcher=FakeFetcher()
        )


class _Closable:
    def __init__(self) -> None:
        self.closed = 0

    async def aclose(self) -> None:
        self.closed += 1


class _BrokenClose:
    async def aclose(self) -> None:
        raise RuntimeError("boom")


async def test_aclose_registry_closes_each_client_once() -> None:
    shared = _Closable()
    registry = AgentRegistry(llm=shared, search=shared, fetcher=_BrokenClose())  # type: ignore[arg-type]
    await aclose_registry(registry)
    assert shared.closed == 1


def test_mcp_wiring_finds_the_builder() -> None:
    builder = load_registry_builder()
    assert builder is build_registry_from_env


def test_prompt_cache_setting() -> None:
    env = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY}
    assert resolve_env_config(env).cache_prompts is True
    assert resolve_env_config({**env, "SECONDREAD_PROMPT_CACHE": "on"}).cache_prompts is True
    assert resolve_env_config({**env, "SECONDREAD_PROMPT_CACHE": "off"}).cache_prompts is False
    with pytest.raises(MissingSetup, match="SECONDREAD_PROMPT_CACHE"):
        resolve_env_config({**env, "SECONDREAD_PROMPT_CACHE": "maybe"})


async def test_prompt_cache_setting_reaches_the_adapter() -> None:
    env = {
        "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
        "TAVILY_API_KEY": TAVILY_KEY,
        "SECONDREAD_PROMPT_CACHE": "on",
    }
    registry = await _build(env)
    try:
        assert isinstance(registry.llm, AnthropicLLM)
        assert registry.llm.cache_prompts is True
    finally:
        await aclose_registry(registry)


async def test_assess_effort_setting() -> None:
    env = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY}
    assert resolve_env_config(env).assess_effort == "medium"
    with pytest.raises(MissingSetup, match="SECONDREAD_ASSESS_EFFORT"):
        resolve_env_config({**env, "SECONDREAD_ASSESS_EFFORT": "none"})
    registry = await _build({**env, "SECONDREAD_ASSESS_EFFORT": "low"})
    try:
        assert isinstance(registry.llm, AnthropicLLM)
        assert registry.llm.tag_effort == {
            "factcheck.assess": "low",
            "devils_advocate.assess": "low",
        }
    finally:
        await aclose_registry(registry)


async def test_devils_advocate_tier_setting() -> None:
    env = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY}
    assert resolve_env_config(env).advocate_tier is ModelTier.MID
    with pytest.raises(MissingSetup, match="SECONDREAD_DEVILS_ADVOCATE_TIER"):
        resolve_env_config({**env, "SECONDREAD_DEVILS_ADVOCATE_TIER": "cheap"})
    registry = await _build({**env, "SECONDREAD_DEVILS_ADVOCATE_TIER": "strong"})
    try:
        advocate = registry.get(AgentName.DEVILS_ADVOCATE)
        assert isinstance(advocate, DevilsAdvocateAgent)
        assert advocate.model_tier is ModelTier.STRONG
    finally:
        await aclose_registry(registry)


async def test_deep_by_length_setting() -> None:
    env = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY}
    assert resolve_env_config(env).deep_by_length is False
    registry = await _build({**env, "SECONDREAD_DEEP_BY_LENGTH": "on"})
    try:
        assert registry.words_per_deep_claim == 150
    finally:
        await aclose_registry(registry)
    registry = await _build(env)
    try:
        assert registry.words_per_deep_claim is None
    finally:
        await aclose_registry(registry)


async def test_memory_first_setting() -> None:
    env = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY}
    assert resolve_env_config(env).memory_first is False
    registry = await _build({**env, "SECONDREAD_MEMORY_FIRST": "on"})
    try:
        checker = registry.get(AgentName.FACTCHECK)
        assert isinstance(checker, FactCheckAgent)
        assert checker.memory_first is True
    finally:
        await aclose_registry(registry)


async def test_citation_check_setting() -> None:
    env = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY}
    assert resolve_env_config(env).check_citations is False
    registry = await _build({**env, "SECONDREAD_CITATION_CHECK": "on"})
    try:
        checker = registry.get(AgentName.FACTCHECK)
        assert isinstance(checker, FactCheckAgent)
        assert checker.check_citations is True
    finally:
        await aclose_registry(registry)


async def test_extraction_cache_setting(tmp_path: Path) -> None:
    from secondread.agents.extractor.cache import CachingExtractor

    env = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY}
    assert resolve_env_config(env).extraction_cache is None
    assert (
        resolve_env_config({**env, "SECONDREAD_EXTRACTION_CACHE": "off"}).extraction_cache is None
    )
    registry = await _build({**env, "SECONDREAD_EXTRACTION_CACHE": str(tmp_path)})
    try:
        extractor = registry.get(AgentName.EXTRACTOR)
        assert isinstance(extractor, CachingExtractor)
        assert extractor.directory == tmp_path
    finally:
        await aclose_registry(registry)
    registry = await _build(env)
    try:
        assert isinstance(registry.get(AgentName.EXTRACTOR), ExtractorAgent)
    finally:
        await aclose_registry(registry)


def test_claim_reuse_setting(tmp_path: Path) -> None:
    keys = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY}
    home = {**keys, "HOME": str(tmp_path / "home")}
    # On by default, in the user's cache folder.
    assert resolve_env_config(home).claim_reuse == str(
        tmp_path / "home" / ".cache" / "secondread" / "claims"
    )
    xdg = {**home, "XDG_CACHE_HOME": str(tmp_path / "xdg")}
    assert resolve_env_config(xdg).claim_reuse == str(tmp_path / "xdg" / "secondread" / "claims")
    assert resolve_env_config({**xdg, "SECONDREAD_CLAIM_REUSE": "on"}).claim_reuse == str(
        tmp_path / "xdg" / "secondread" / "claims"
    )
    # Off, or a folder of the user's choosing.
    for off in ("off", "0", "false", "no"):
        assert resolve_env_config({**home, "SECONDREAD_CLAIM_REUSE": off}).claim_reuse is None
    own = str(tmp_path / "mine")
    assert resolve_env_config({**home, "SECONDREAD_CLAIM_REUSE": own}).claim_reuse == own
    # No home or cache folder named: nothing is stored.
    assert resolve_env_config(keys).claim_reuse is None


async def test_claim_reuse_reaches_the_extractor(tmp_path: Path) -> None:
    env = {
        "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
        "TAVILY_API_KEY": TAVILY_KEY,
        "SECONDREAD_CLAIM_REUSE": str(tmp_path / "claims"),
    }
    registry = await _build(env)
    try:
        extractor = registry.get(AgentName.EXTRACTOR)
        assert isinstance(extractor, ExtractorAgent)
        assert extractor.reuse is not None
        assert extractor.reuse.directory == tmp_path / "claims"
        assert not (tmp_path / "claims").exists()  # created on first save only
    finally:
        await aclose_registry(registry)
    registry = await _build({**env, "SECONDREAD_CLAIM_REUSE": "off"})
    try:
        extractor = registry.get(AgentName.EXTRACTOR)
        assert isinstance(extractor, ExtractorAgent) and extractor.reuse is None
    finally:
        await aclose_registry(registry)


def test_review_cache_setting(tmp_path: Path) -> None:
    keys = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY}
    home = {**keys, "HOME": str(tmp_path / "home")}
    # On by default, in the user's cache folder, for 24 hours.
    config = resolve_env_config(home)
    assert config.review_cache == str(tmp_path / "home" / ".cache" / "secondread" / "review")
    assert (config.search_cache_hours, config.verdict_cache_hours) == (24.0, 24.0)
    xdg = {**home, "XDG_CACHE_HOME": str(tmp_path / "xdg")}
    assert resolve_env_config(xdg).review_cache == str(tmp_path / "xdg" / "secondread" / "review")
    assert resolve_env_config({**xdg, "SECONDREAD_REVIEW_CACHE": "on"}).review_cache == str(
        tmp_path / "xdg" / "secondread" / "review"
    )
    # Off, or a folder of the user's choosing.
    for off in ("off", "0", "false", "no"):
        assert resolve_env_config({**home, "SECONDREAD_REVIEW_CACHE": off}).review_cache is None
    own = str(tmp_path / "mine")
    assert resolve_env_config({**home, "SECONDREAD_REVIEW_CACHE": own}).review_cache == own
    # No home or cache folder named: nothing is stored.
    assert resolve_env_config(keys).review_cache is None
    # How long entries last.
    hours = {"SECONDREAD_SEARCH_CACHE_HOURS": "6", "SECONDREAD_VERDICT_CACHE_HOURS": "0.5"}
    config = resolve_env_config({**home, **hours})
    assert (config.search_cache_hours, config.verdict_cache_hours) == (6.0, 0.5)
    for bad in ("0", "-1", "soon", "inf", "nan"):
        with pytest.raises(MissingSetup, match="SECONDREAD_SEARCH_CACHE_HOURS"):
            resolve_env_config({**home, "SECONDREAD_SEARCH_CACHE_HOURS": bad})
        with pytest.raises(MissingSetup, match="SECONDREAD_VERDICT_CACHE_HOURS"):
            resolve_env_config({**home, "SECONDREAD_VERDICT_CACHE_HOURS": bad})


async def test_review_cache_wraps_search_fetch_and_fact_check(tmp_path: Path) -> None:
    env = {
        "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
        "TAVILY_API_KEY": TAVILY_KEY,
        "SECONDREAD_REVIEW_CACHE": str(tmp_path / "review"),
        "SECONDREAD_SEARCH_CACHE_HOURS": "6",
        "SECONDREAD_VERDICT_CACHE_HOURS": "12",
    }
    registry = await _build(env)
    try:
        search, fetcher = registry.search, registry.fetcher
        assert isinstance(search, CachingSearchClient)
        assert isinstance(search.inner, TavilySearch)
        assert search.provider == "tavily"
        assert search.cache.directory == tmp_path / "review" / "search"
        assert search.cache.ttl == timedelta(hours=6)
        assert isinstance(fetcher, CachingFetcher)
        assert isinstance(fetcher.inner, HttpFetcher)  # the SSRF-guarded fetcher
        assert fetcher.cache.directory == tmp_path / "review" / "pages"
        factcheck = registry.get(AgentName.FACTCHECK)
        assert isinstance(factcheck, FactCheckAgent)
        assert factcheck.verdict_cache is not None
        assert factcheck.verdict_cache.cache.directory == tmp_path / "review" / "verdicts"
        assert factcheck.verdict_cache.cache.ttl == timedelta(hours=12)
        advocate = registry.get(AgentName.DEVILS_ADVOCATE)
        assert isinstance(advocate, DevilsAdvocateAgent) and advocate.research_cache is not None
        assert advocate.research_cache.cache.directory == tmp_path / "review" / "counter"
        copyedit = registry.get(AgentName.COPYEDIT)
        assert isinstance(copyedit, CopyEditAgent) and copyedit.edit_cache is not None
        assert copyedit.edit_cache.cache.directory == tmp_path / "review" / "edits"
        assert copyedit.edit_cache.cache.ttl == timedelta(hours=12)
        _assert_no_keys(repr(search) + repr(fetcher))
        assert not (tmp_path / "review").exists()  # created on first store only
    finally:
        await aclose_registry(registry)
    registry = await _build({**env, "SECONDREAD_REVIEW_CACHE": "off"})
    try:
        assert isinstance(registry.search, TavilySearch)
        assert isinstance(registry.fetcher, HttpFetcher)
        factcheck = registry.get(AgentName.FACTCHECK)
        assert isinstance(factcheck, FactCheckAgent) and factcheck.verdict_cache is None
    finally:
        await aclose_registry(registry)


def test_extraction_and_copy_edit_run_on_the_strong_tier() -> None:
    agents = {a.name: a for a in default_agents()}
    extractor, copyedit = agents[AgentName.EXTRACTOR], agents[AgentName.COPYEDIT]
    assert isinstance(extractor, ExtractorAgent) and extractor.model_tier is ModelTier.STRONG
    assert isinstance(copyedit, CopyEditAgent) and copyedit.model_tier is ModelTier.STRONG
    advocate, structure = agents[AgentName.DEVILS_ADVOCATE], agents[AgentName.STRUCTURE]
    assert isinstance(advocate, DevilsAdvocateAgent) and advocate.model_tier is ModelTier.MID
    assert isinstance(structure, StructureAgent) and structure.model_tier is ModelTier.MID


# --- SECONDREAD_SEARCH_PROXY ---------------------------------------------------

PROXY_URL = "http://proxyuser:SECRET-proxy-pw@proxy.example:3128"


def _fetcher_has_no_proxy(fetcher: object) -> bool:
    assert isinstance(fetcher, HttpFetcher)
    client = fetcher._client
    return client._mounts == {} and client.trust_env is False


async def test_search_proxy_unset_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(var, "http://env-proxy.invalid:3128")
    env = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY}
    assert resolve_env_config(env).search_proxy is None
    for off in ("", "  ", "off"):
        assert resolve_env_config({**env, "SECONDREAD_SEARCH_PROXY": off}).search_proxy is None
    registry = await _build(env)
    try:
        assert isinstance(registry.search, TavilySearch)
        assert registry.search.uses_proxy is False
        assert registry.search._client._mounts == {}
        assert _fetcher_has_no_proxy(registry.fetcher)
    finally:
        await aclose_registry(registry)


async def test_search_proxy_reaches_search_but_never_the_fetcher(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    env = {
        "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
        "TAVILY_API_KEY": TAVILY_KEY,
        "SECONDREAD_SEARCH_PROXY": PROXY_URL,
    }
    config = resolve_env_config(env)
    assert config.search_proxy == PROXY_URL
    assert "SECRET-proxy-pw" not in repr(config)
    registry = await _build(env)
    try:
        assert isinstance(registry.search, TavilySearch)
        assert registry.search.uses_proxy is True
        assert registry.search._client._mounts != {}
        assert _fetcher_has_no_proxy(registry.fetcher)
        assert "SECRET-proxy-pw" not in caplog.text
        assert "search_proxy=on" in caplog.text
    finally:
        await aclose_registry(registry)


async def test_build_registry_search_proxy_does_not_touch_the_default_fetcher() -> None:
    registry = build_registry(
        llm=FakeLLM(),
        search_provider="tavily",
        search_api_key=TAVILY_KEY,
        search_proxy=PROXY_URL,
    )
    try:
        assert isinstance(registry.search, TavilySearch)
        assert registry.search.uses_proxy is True
        assert _fetcher_has_no_proxy(registry.fetcher)
    finally:
        await aclose_registry(registry)


@pytest.mark.parametrize(
    "bad",
    [
        "proxy.example:3128",
        "ftp://proxy.example",
        "socks5://proxy.example:1080",
        "http://",
        "http://user:SECRET-proxy-pw@h:notaport",
    ],
)
def test_search_proxy_must_be_an_http_url(bad: str) -> None:
    env = {
        "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
        "TAVILY_API_KEY": TAVILY_KEY,
        "SECONDREAD_SEARCH_PROXY": bad,
    }
    with pytest.raises(MissingSetup) as info:
        resolve_env_config(env)
    message = str(info.value)
    assert "SECONDREAD_SEARCH_PROXY must be an http:// or https:// proxy URL" in message
    assert "SECRET-proxy-pw" not in message


async def test_search_proxy_with_anthropic_search_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "SECONDREAD_SEARCH_PROXY": PROXY_URL}
    registry = await _build(env)
    try:
        assert isinstance(registry.search, AnthropicSearch)
        assert "applies only to Tavily, Brave and Exa" in caplog.text
        assert "SECRET-proxy-pw" not in caplog.text
        assert _fetcher_has_no_proxy(registry.fetcher)
    finally:
        await aclose_registry(registry)


async def test_without_review_cache_unwraps_and_leaves_the_original(tmp_path: Path) -> None:
    from secondread.registry import without_review_cache

    env = {
        "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
        "TAVILY_API_KEY": TAVILY_KEY,
        "SECONDREAD_REVIEW_CACHE": str(tmp_path / "review"),
    }
    registry = await _build(env)
    try:
        bare = without_review_cache(registry)
        assert isinstance(bare.search, TavilySearch)
        assert isinstance(bare.fetcher, HttpFetcher)
        factcheck = bare.get(AgentName.FACTCHECK)
        assert isinstance(factcheck, FactCheckAgent) and factcheck.verdict_cache is None
        advocate, copyedit = bare.get(AgentName.DEVILS_ADVOCATE), bare.get(AgentName.COPYEDIT)
        assert isinstance(advocate, DevilsAdvocateAgent) and advocate.research_cache is None
        assert isinstance(copyedit, CopyEditAgent) and copyedit.edit_cache is None
        assert bare.words_per_deep_claim == registry.words_per_deep_claim
        # The original keeps its caches (the MCP server reuses it).
        assert isinstance(registry.search, CachingSearchClient)
        original = registry.get(AgentName.FACTCHECK)
        assert isinstance(original, FactCheckAgent) and original.verdict_cache is not None
        kept = registry.get(AgentName.COPYEDIT)
        assert isinstance(kept, CopyEditAgent) and kept.edit_cache is not None
    finally:
        await aclose_registry(registry)


def test_clear_review_cache_on_a_missing_folder(tmp_path: Path) -> None:
    from secondread.registry import clear_review_cache

    assert clear_review_cache(tmp_path / "nowhere") == 0
    assert not (tmp_path / "nowhere").exists()


async def test_cheap_prompts_setting() -> None:
    env = {"ANTHROPIC_API_KEY": ANTHROPIC_KEY, "TAVILY_API_KEY": TAVILY_KEY}
    assert resolve_env_config(env).cheap_prompts == CHEAP_PROMPTS_DEFAULT
    assert resolve_env_config({**env, "SECONDREAD_CHEAP_PROMPTS": "off"}).cheap_prompts == ()
    chosen = resolve_env_config(
        {**env, "SECONDREAD_CHEAP_PROMPTS": "factcheck.assess, Copyedit.Edit,factcheck.assess"}
    )
    assert chosen.cheap_prompts == ("factcheck.assess", "copyedit.edit")
    with pytest.raises(MissingSetup, match="SECONDREAD_CHEAP_PROMPTS"):
        resolve_env_config({**env, "SECONDREAD_CHEAP_PROMPTS": "extractor.extract"})
    registry = await _build(env)
    try:
        assert isinstance(registry.llm, AnthropicLLM)
        assert registry.llm.tag_tiers == dict.fromkeys(CHEAP_PROMPTS_DEFAULT, ModelTier.CHEAP)
    finally:
        await aclose_registry(registry)


def test_cheap_prompts_name_real_prompts() -> None:
    from secondread.agents.copyedit import prompts as copyedit
    from secondread.agents.devils_advocate import prompts as advocate
    from secondread.agents.factcheck import prompts as factcheck
    from secondread.agents.originality import quotes
    from secondread.agents.structure import prompts as structure

    tags = {
        value
        for module in (copyedit, advocate, factcheck, quotes, structure)
        for name, value in vars(module).items()
        if name.startswith("TAG_") and isinstance(value, str)
    }
    assert set(CHEAP_PROMPTS_ALLOWED) <= tags
