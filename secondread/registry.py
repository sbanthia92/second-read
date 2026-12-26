"""Real pipeline wiring: the six agents plus LLM, search and fetch providers.

``build_registry_from_env()`` is what the CLI (``secondread review``) and the
local MCP server (``secondread.mcp_local.wiring``) call. It reads:

| Variable | Meaning |
| --- | --- |
| ``ANTHROPIC_API_KEY`` | LLM key (required) |
| ``TAVILY_API_KEY`` | search key (recommended; without it, Anthropic web search) |
| ``SECONDREAD_SEARCH_PROVIDER`` | ``tavily`` or ``anthropic``: force a search provider |
| ``SECONDREAD_SEARCH_PROXY`` | proxy URL for Tavily/Brave/Exa search only (default off) |
| ``SECONDREAD_MODEL_CHEAP`` / ``_MID`` / ``_STRONG`` | per-tier model overrides |
| ``SECONDREAD_ASSESS_EFFORT`` | effort for assessing evidence (low, medium, high) |
| ``SECONDREAD_DEVILS_ADVOCATE_TIER`` | model tier for the devil's advocate (mid default, strong) |
| ``SECONDREAD_CHEAP_PROMPTS`` | prompts to run on the cheap tier (comma list, or ``off``) |
| ``SECONDREAD_DEEP_BY_LENGTH`` | ``on`` / ``off``: scale deep research to document length |
| ``SECONDREAD_MEMORY_FIRST`` | ``on`` / ``off``: no deep research for claims settled from memory |
| ``SECONDREAD_CITATION_CHECK`` | ``on`` / ``off``: check each cited excerpt (default off) |
| ``SECONDREAD_EXTRACTION_CACHE`` | directory: reuse claims for a re-review of the same text |
| ``SECONDREAD_CLAIM_REUSE`` | ``off`` or a directory: reuse claims of unchanged sentences |
| ``SECONDREAD_REVIEW_CACHE`` | ``off`` or a directory: reuse the results of recent reviews |
| ``SECONDREAD_SEARCH_CACHE_HOURS`` | hours to reuse searches and pages (default 24) |
| ``SECONDREAD_VERDICT_CACHE_HOURS`` | hours to reuse verdicts, counter-evidence and copy edits |
| ``SECONDREAD_PROMPT_CACHE`` | ``on`` / ``off``: cache system prompts (default on) |

The model provider is Anthropic. Search uses Tavily when ``TAVILY_API_KEY``
is set, else Anthropic's web search tool on the model key. Adapters for OpenAI
(``secondread.providers.llm``) and for other search providers
(``secondread.providers.search``) exist but are not offered here until they
have been verified against the live services; ``build_registry`` still accepts
them explicitly.

Missing keys raise ``MissingSetup`` naming the variables, never their values.
Nothing built here puts a key in its ``repr``; keys are never logged.

``build_registry(...)`` takes explicit clients (or provider names and keys)
for tests and embedding. ``aclose_registry`` closes the HTTP clients.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import logging
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from secondread.agents.copyedit import CopyEditAgent
from secondread.agents.devils_advocate import DevilsAdvocateAgent
from secondread.agents.extractor import ExtractorAgent
from secondread.agents.extractor.cache import CachingExtractor
from secondread.agents.extractor.reuse import ClaimReuseStore
from secondread.agents.factcheck import FactCheckAgent
from secondread.agents.originality import OriginalityAgent
from secondread.agents.structure import StructureAgent
from secondread.contracts import (
    Agent,
    Fetcher,
    LLMClient,
    MissingSetup,
    ModelTier,
    SearchClient,
)
from secondread.orchestrator import AgentRegistry
from secondread.orchestrator.planning import WORDS_PER_DEEP_CLAIM
from secondread.providers.cache import (
    DEFAULT_SEARCH_HOURS,
    DEFAULT_VERDICT_HOURS,
    CachedEdits,
    CachedResearch,
    CachingFetcher,
    CachingSearchClient,
    ResultCache,
    VerdictCache,
)

log = logging.getLogger(__name__)

__all__ = [
    "AGENT_TIERS",
    "ASSESS_EFFORT_ENV",
    "CHEAP_PROMPTS_ALLOWED",
    "CHEAP_PROMPTS_DEFAULT",
    "CHEAP_PROMPTS_ENV",
    "CITATION_CHECK_ENV",
    "CLAIM_REUSE_ENV",
    "DEEP_BY_LENGTH_ENV",
    "DEVILS_ADVOCATE_TIER_ENV",
    "EXTRACTION_CACHE_ENV",
    "LLM_KEY_VARS",
    "LLM_PROVIDER_ENV",
    "MEMORY_FIRST_ENV",
    "MODEL_ENV",
    "PROMPT_CACHE_ENV",
    "REVIEW_CACHE_ENV",
    "SEARCH_CACHE_HOURS_ENV",
    "SEARCH_KEY_VARS",
    "SEARCH_PROVIDER_ENV",
    "SEARCH_PROXY_ENV",
    "VERDICT_CACHE_HOURS_ENV",
    "EnvConfig",
    "aclose_registry",
    "build_registry",
    "build_registry_from_env",
    "clear_review_cache",
    "default_agents",
    "resolve_env_config",
    "review_cache_dir",
    "without_review_cache",
]

LLM_PROVIDER_ENV = "SECONDREAD_LLM_PROVIDER"
SEARCH_PROVIDER_ENV = "SECONDREAD_SEARCH_PROVIDER"
SEARCH_PROXY_ENV = "SECONDREAD_SEARCH_PROXY"
"""Opt-in proxy URL for the HTTP search clients (Tavily, Brave, Exa) only.

Unset, search connects directly and ignores proxy environment variables. The
page fetcher never uses a proxy: its SSRF checks rely on connecting itself.
The URL may carry credentials, so it is never logged or shown in errors."""
_PROXY_SCHEMES = ("http", "https")

LLM_KEY_VARS: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
}
"""Supported LLM provider -> env var holding its key.

Only providers verified against the live service are offered."""

SEARCH_KEY_VARS: dict[str, str] = {
    "tavily": "TAVILY_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}
"""Supported search provider -> env var holding its key, in order of preference.

Tavily is recommended. Without ``TAVILY_API_KEY``, search falls back to
Anthropic's web search tool on the model key (``AnthropicSearch``).

A subset of ``secondread.providers.search.config.PROVIDERS`` (checked in
tests): only providers verified against the live service are offered.
"""

ASSESS_EFFORT_ENV = "SECONDREAD_ASSESS_EFFORT"
ASSESS_EFFORT_DEFAULT = "medium"
ASSESS_TAGS = ("factcheck.assess", "devils_advocate.assess")
"""Prompt tags that judge how retrieved sources bear on a claim."""
_EFFORTS = ("low", "medium", "high")

DEVILS_ADVOCATE_TIER_ENV = "SECONDREAD_DEVILS_ADVOCATE_TIER"
AGENT_TIERS: dict[str, ModelTier] = {
    "extractor": ModelTier.STRONG,
    "copyedit": ModelTier.STRONG,
}
"""Agents that run on a different tier in real reviews than their class default:
claim extraction and copy edit on the strong tier (Opus). Missed claims cost
catches downstream, and the copy editor on the cheap tier trailed a single
Opus prompt on grammar."""

CHEAP_PROMPTS_ENV = "SECONDREAD_CHEAP_PROMPTS"
CHEAP_PROMPTS_DEFAULT: tuple[str, ...] = (
    "factcheck.queries",
    "factcheck.retry",
    "devils_advocate.plan",
)
"""Prompts that only write search queries, so they run on the cheap tier (Haiku)
by default. Judging sources and verdicts stays on the tiers above."""
CHEAP_PROMPTS_ALLOWED: tuple[str, ...] = (
    *CHEAP_PROMPTS_DEFAULT,
    "factcheck.assess",
    "factcheck.judge",
    "devils_advocate.assess",
    "devils_advocate.rebut",
    "copyedit.edit",
    "structure.review",
    "structure.design_doc",
    "originality.quotes",
)
"""Prompts ``SECONDREAD_CHEAP_PROMPTS`` may name. Claim extraction, planning and
debate rulings are left out: they shape the whole review."""

DEVILS_ADVOCATE_TIER_DEFAULT = ModelTier.MID
_ADVOCATE_TIERS = (ModelTier.STRONG, ModelTier.MID)

DEEP_BY_LENGTH_ENV = "SECONDREAD_DEEP_BY_LENGTH"
DEEP_BY_LENGTH_DEFAULT = False

EXTRACTION_CACHE_ENV = "SECONDREAD_EXTRACTION_CACHE"

CLAIM_REUSE_ENV = "SECONDREAD_CLAIM_REUSE"
CLAIM_REUSE_SUBDIR = ("secondread", "claims")
"""Default store: ``$XDG_CACHE_HOME/secondread/claims``, else ``~/.cache/secondread/claims``."""


def _cache_base(env: Mapping[str, str]) -> str | None:
    """``$XDG_CACHE_HOME``, else ``~/.cache``, or None if ``env`` names neither."""
    base = (env.get("XDG_CACHE_HOME") or "").strip()
    if not base:
        home = (env.get("HOME") or env.get("USERPROFILE") or "").strip()
        if not home:
            return None
        base = os.path.join(home, ".cache")
    return base


def default_claim_reuse_dir(env: Mapping[str, str]) -> str | None:
    """The default sentence-level claim store for ``env``, or None if it names no
    cache or home directory (then reuse stays off)."""
    base = _cache_base(env)
    return None if base is None else os.path.join(base, *CLAIM_REUSE_SUBDIR)


REVIEW_CACHE_ENV = "SECONDREAD_REVIEW_CACHE"
REVIEW_CACHE_SUBDIR = ("secondread", "review")
"""Default review cache: ``$XDG_CACHE_HOME/secondread/review``, else
``~/.cache/secondread/review``, with one folder per ``REVIEW_CACHE_PARTS`` inside."""
SEARCH_CACHE_HOURS_ENV = "SECONDREAD_SEARCH_CACHE_HOURS"
VERDICT_CACHE_HOURS_ENV = "SECONDREAD_VERDICT_CACHE_HOURS"


def default_review_cache_dir(env: Mapping[str, str]) -> str | None:
    """The default review cache for ``env``, or None if it names no cache or home
    directory (then the review cache stays off)."""
    base = _cache_base(env)
    return None if base is None else os.path.join(base, *REVIEW_CACHE_SUBDIR)


def review_cache_dir(env: Mapping[str, str]) -> str | None:
    """Where the review cache lives for ``env``, whether or not it is switched on:
    the folder ``SECONDREAD_REVIEW_CACHE`` names, else the default. Used by
    ``secondread cache clear``."""
    value = _get(env, REVIEW_CACHE_ENV)
    if value and value.lower() not in _ON | _OFF:
        return value
    return default_review_cache_dir(env)


REVIEW_CACHE_PARTS = ("search", "pages", "verdicts", "counter", "edits")
"""The review cache's subfolders: searches, fetched pages, verdicts, the devil's
advocate's counter-evidence and copy edits."""


def clear_review_cache(directory: str | os.PathLike[str]) -> int:
    """Delete the review cache's entries under ``directory``; returns how many.

    Only ``*.json`` entries (and leftover temporary files) inside the
    ``REVIEW_CACHE_PARTS`` subfolders are removed, then those subfolders if
    they are empty: never anything else, even when the setting
    points at a folder that holds other files.
    """
    removed = 0
    for part in REVIEW_CACHE_PARTS:
        folder = Path(directory) / part
        if not folder.is_dir():
            continue
        for entry in folder.iterdir():
            if entry.is_file() and entry.suffix == ".json":
                entry.unlink(missing_ok=True)
                removed += 1
        with contextlib.suppress(OSError):
            folder.rmdir()  # only if empty
    return removed


def without_review_cache(registry: AgentRegistry) -> AgentRegistry:
    """``registry`` with the review cache bypassed: nothing cached is read, and
    nothing new is stored."""
    search = registry.search
    if isinstance(search, CachingSearchClient):
        search = search.inner
    fetcher = registry.fetcher
    if isinstance(fetcher, CachingFetcher):
        fetcher = fetcher.inner
    agents: dict[str, Agent] = {}
    for name, agent in registry.agents.items():
        if isinstance(agent, FactCheckAgent) and agent.verdict_cache is not None:
            agent = copy.copy(agent)
            agent.verdict_cache = None
        elif isinstance(agent, DevilsAdvocateAgent) and agent.research_cache is not None:
            agent = copy.copy(agent)
            agent.research_cache = None
        elif isinstance(agent, CopyEditAgent) and agent.edit_cache is not None:
            agent = copy.copy(agent)
            agent.edit_cache = None
        agents[name] = agent
    return AgentRegistry(
        llm=registry.llm,
        search=search,
        fetcher=fetcher,
        agents=agents,
        words_per_deep_claim=registry.words_per_deep_claim,
    )


CITATION_CHECK_ENV = "SECONDREAD_CITATION_CHECK"
CITATION_CHECK_DEFAULT = False

MEMORY_FIRST_ENV = "SECONDREAD_MEMORY_FIRST"
MEMORY_FIRST_DEFAULT = False

PROMPT_CACHE_ENV = "SECONDREAD_PROMPT_CACHE"
PROMPT_CACHE_DEFAULT = True

_ON = {"1", "on", "true", "yes"}
_OFF = {"0", "off", "false", "no"}

MODEL_ENV: dict[ModelTier, str] = {
    ModelTier.CHEAP: "SECONDREAD_MODEL_CHEAP",
    ModelTier.MID: "SECONDREAD_MODEL_MID",
    ModelTier.STRONG: "SECONDREAD_MODEL_STRONG",
}
"""Per-tier model override variables."""


@dataclass(frozen=True)
class EnvConfig:
    """Provider choice resolved from the environment. Keys never show in ``repr``."""

    llm_provider: str
    search_provider: str
    llm_api_key: str = field(repr=False)
    search_api_key: str = field(repr=False)
    models: dict[ModelTier, str] = field(default_factory=dict)
    cache_prompts: bool = PROMPT_CACHE_DEFAULT
    assess_effort: str = ASSESS_EFFORT_DEFAULT
    advocate_tier: ModelTier = DEVILS_ADVOCATE_TIER_DEFAULT
    cheap_prompts: tuple[str, ...] = CHEAP_PROMPTS_DEFAULT
    deep_by_length: bool = DEEP_BY_LENGTH_DEFAULT
    memory_first: bool = MEMORY_FIRST_DEFAULT
    check_citations: bool = CITATION_CHECK_DEFAULT
    extraction_cache: str | None = None
    claim_reuse: str | None = None
    review_cache: str | None = None
    search_cache_hours: float = DEFAULT_SEARCH_HOURS
    verdict_cache_hours: float = DEFAULT_VERDICT_HOURS
    search_proxy: str | None = field(default=None, repr=False)


def _get(env: Mapping[str, str], name: str) -> str:
    return (env.get(name) or "").strip()


def _flag(env: Mapping[str, str], name: str, default: bool, problems: list[str]) -> bool:
    value = _get(env, name).lower()
    if not value:
        return default
    if value in _ON:
        return True
    if value in _OFF:
        return False
    problems.append(f"{name} must be on or off")
    return default


def _choose(
    env: Mapping[str, str],
    *,
    kind: str,
    override_var: str,
    key_vars: Mapping[str, str],
    problems: list[str],
) -> tuple[str, str] | None:
    """Pick ``(provider, key)`` or append a safe problem description."""
    requested = _get(env, override_var).lower()
    if requested:
        if requested not in key_vars:
            known = ", ".join(key_vars)
            problems.append(f"{override_var} must be one of: {known}")
            return None
        key = _get(env, key_vars[requested])
        if not key:
            problems.append(
                f"{override_var}={requested} but {key_vars[requested]} is not set (no {kind} key)"
            )
            return None
        return requested, key
    for provider, var in key_vars.items():
        key = _get(env, var)
        if key:
            return provider, key
    names = list(key_vars.values())
    wanted = names[0] if len(names) == 1 else "one of " + ", ".join(names)
    problems.append(f"no {kind} key: set {wanted}")
    return None


def _hours(env: Mapping[str, str], name: str, default: float, problems: list[str]) -> float:
    value = _get(env, name)
    if not value:
        return default
    try:
        hours = float(value)
    except ValueError:
        hours = -1.0
    if not 0 < hours < float("inf"):
        problems.append(f"{name} must be a positive number of hours")
        return default
    return hours


def _proxy(env: Mapping[str, str], problems: list[str]) -> str | None:
    value = _get(env, SEARCH_PROXY_ENV)
    if not value or value.lower() in _OFF:
        return None
    try:
        parts = urlsplit(value)
        valid = parts.scheme.lower() in _PROXY_SCHEMES and bool(parts.hostname)
        _ = parts.port  # raises ValueError on a bad port
    except ValueError:
        valid = False
    if not valid:
        # Never echo the value: a proxy URL can hold a username and password.
        problems.append(f"{SEARCH_PROXY_ENV} must be an http:// or https:// proxy URL")
        return None
    return value


def resolve_env_config(env: Mapping[str, str] | None = None) -> EnvConfig:
    """Resolve providers, keys and model overrides from ``env`` (default ``os.environ``).

    Raises ``MissingSetup`` listing every missing variable (names only).
    """
    source: Mapping[str, str] = os.environ if env is None else env
    problems: list[str] = []
    llm = _choose(
        source,
        kind="LLM",
        override_var=LLM_PROVIDER_ENV,
        key_vars=LLM_KEY_VARS,
        problems=problems,
    )
    search = _choose(
        source,
        kind="search",
        override_var=SEARCH_PROVIDER_ENV,
        key_vars=SEARCH_KEY_VARS,
        problems=problems,
    )
    cache_prompts = _flag(source, PROMPT_CACHE_ENV, PROMPT_CACHE_DEFAULT, problems)
    deep_by_length = _flag(source, DEEP_BY_LENGTH_ENV, DEEP_BY_LENGTH_DEFAULT, problems)
    memory_first = _flag(source, MEMORY_FIRST_ENV, MEMORY_FIRST_DEFAULT, problems)
    check_citations = _flag(source, CITATION_CHECK_ENV, CITATION_CHECK_DEFAULT, problems)
    search_proxy = _proxy(source, problems)
    extraction_cache = _get(source, EXTRACTION_CACHE_ENV) or None
    if extraction_cache is not None and extraction_cache.lower() in _OFF:
        extraction_cache = None
    claim_reuse: str | None = _get(source, CLAIM_REUSE_ENV)
    if claim_reuse and claim_reuse.lower() in _OFF:
        claim_reuse = None
    elif not claim_reuse or claim_reuse.lower() in _ON:
        claim_reuse = default_claim_reuse_dir(source)
    review_cache: str | None = (
        None if _get(source, REVIEW_CACHE_ENV).lower() in _OFF else review_cache_dir(source)
    )
    search_cache_hours = _hours(source, SEARCH_CACHE_HOURS_ENV, DEFAULT_SEARCH_HOURS, problems)
    verdict_cache_hours = _hours(source, VERDICT_CACHE_HOURS_ENV, DEFAULT_VERDICT_HOURS, problems)
    assess_effort = _get(source, ASSESS_EFFORT_ENV).lower() or ASSESS_EFFORT_DEFAULT
    if assess_effort not in _EFFORTS:
        problems.append(f"{ASSESS_EFFORT_ENV} must be one of: {', '.join(_EFFORTS)}")
    advocate_tier = DEVILS_ADVOCATE_TIER_DEFAULT
    requested_tier = _get(source, DEVILS_ADVOCATE_TIER_ENV).lower()
    if requested_tier:
        if requested_tier in {t.value for t in _ADVOCATE_TIERS}:
            advocate_tier = ModelTier(requested_tier)
        else:
            problems.append(f"{DEVILS_ADVOCATE_TIER_ENV} must be one of: strong, mid")
    cheap_prompts = _cheap_prompts(source, problems)
    if llm is None or search is None or problems:
        raise MissingSetup("Second Read is not set up: " + "; ".join(problems) + ".")
    models = {tier: value for tier, var in MODEL_ENV.items() if (value := _get(source, var))}
    return EnvConfig(
        llm_provider=llm[0],
        llm_api_key=llm[1],
        search_provider=search[0],
        search_api_key=search[1],
        models=models,
        cache_prompts=cache_prompts,
        assess_effort=assess_effort,
        advocate_tier=advocate_tier,
        cheap_prompts=cheap_prompts,
        deep_by_length=deep_by_length,
        memory_first=memory_first,
        check_citations=check_citations,
        extraction_cache=extraction_cache,
        claim_reuse=claim_reuse,
        review_cache=review_cache,
        search_cache_hours=search_cache_hours,
        verdict_cache_hours=verdict_cache_hours,
        search_proxy=search_proxy,
    )


def _cheap_prompts(env: Mapping[str, str], problems: list[str]) -> tuple[str, ...]:
    """The prompts ``SECONDREAD_CHEAP_PROMPTS`` moves to the cheap tier."""
    value = _get(env, CHEAP_PROMPTS_ENV)
    if not value:
        return CHEAP_PROMPTS_DEFAULT
    if value.lower() in _OFF:
        return ()
    tags = tuple(dict.fromkeys(t.strip().lower() for t in value.split(",") if t.strip()))
    unknown = [t for t in tags if t not in CHEAP_PROMPTS_ALLOWED]
    if unknown:
        problems.append(
            f"{CHEAP_PROMPTS_ENV} may name only: {', '.join(CHEAP_PROMPTS_ALLOWED)}, or off"
        )
        return CHEAP_PROMPTS_DEFAULT
    return tags


def default_agents(
    *,
    advocate_tier: ModelTier = DEVILS_ADVOCATE_TIER_DEFAULT,
    memory_first: bool = MEMORY_FIRST_DEFAULT,
    check_citations: bool = CITATION_CHECK_DEFAULT,
    extraction_cache: str | None = None,
    claim_reuse: str | None = None,
    review_cache: str | None = None,
    verdict_cache_hours: float = DEFAULT_VERDICT_HOURS,
) -> list[Agent]:
    """The six real agents with their default settings.

    ``extraction_cache`` (a directory) wraps the extractor in
    ``CachingExtractor``, so a re-review of the same text reuses its claims.
    ``claim_reuse`` (a directory) lets the extractor reuse the claims of
    unchanged sentences (``ClaimReuseStore``). ``review_cache`` (a directory)
    lets the fact-checker reuse verdicts, the devil's advocate counter-evidence
    and the copy editor edits for the unchanged parts of a draft, for
    ``verdict_cache_hours``. All are off here;
    ``build_registry_from_env`` turns claim reuse and the review cache on by
    default.
    """
    store = ClaimReuseStore(claim_reuse) if claim_reuse else None
    extractor: Agent = ExtractorAgent(model_tier=AGENT_TIERS["extractor"], reuse=store)
    if extraction_cache:
        extractor = CachingExtractor(extractor, extraction_cache)
    verdicts: VerdictCache | None = None
    research: ResultCache[CachedResearch] | None = None
    edits: ResultCache[CachedEdits] | None = None
    if review_cache:
        root, hours = Path(review_cache), verdict_cache_hours
        verdicts = VerdictCache(root / "verdicts", ttl_hours=hours)
        research = ResultCache(root / "counter", CachedResearch, label="counter", ttl_hours=hours)
        edits = ResultCache(root / "edits", CachedEdits, label="edits", ttl_hours=hours)
    return [
        extractor,
        FactCheckAgent(
            memory_first=memory_first,
            check_citations=check_citations,
            verdict_cache=verdicts,
        ),
        DevilsAdvocateAgent(model_tier=advocate_tier, research_cache=research),
        CopyEditAgent(model_tier=AGENT_TIERS["copyedit"], edit_cache=edits),
        StructureAgent(),
        OriginalityAgent(recognise_quotes=True),
    ]


def build_registry(
    *,
    llm: LLMClient | None = None,
    search: SearchClient | None = None,
    fetcher: Fetcher | None = None,
    agents: Iterable[Agent] | None = None,
    llm_provider: str | None = None,
    llm_api_key: str | None = None,
    search_provider: str | None = None,
    search_api_key: str | None = None,
    models: Mapping[ModelTier | str, str] | None = None,
    llm_options: Mapping[str, object] | None = None,
    words_per_deep_claim: int | None = None,
    search_proxy: str | None = None,
    review_cache: str | None = None,
    search_cache_hours: float = DEFAULT_SEARCH_HOURS,
) -> AgentRegistry:
    """Build a registry from explicit clients, or from provider names and keys.

    Pass ``llm`` or (``llm_provider`` and ``llm_api_key``); likewise ``search``
    or (``search_provider`` and ``search_api_key``). ``fetcher`` defaults to
    the SSRF-safe ``HttpFetcher`` and ``agents`` to ``default_agents()``.
    ``llm_options`` are passed to the LLM adapter (for example
    ``cache_prompts``). ``words_per_deep_claim`` scales deep research to the
    document's length (see ``AgentRegistry``). ``search_proxy`` routes the
    Tavily, Brave or Exa client built from ``search_provider`` through that
    proxy (Anthropic search ignores it); the fetcher never gets a proxy.
    ``review_cache`` (a directory) wraps search and fetcher so results and
    pages are reused for ``search_cache_hours`` (``CachingSearchClient``,
    ``CachingFetcher``); a page that is not cached is still fetched through
    the SSRF-guarded fetcher. Off by default here.
    """
    if llm is None:
        if not llm_provider or not llm_api_key:
            raise MissingSetup("build_registry needs `llm` or `llm_provider` and `llm_api_key`")
        from secondread.providers.llm import make_llm_client

        try:
            llm = make_llm_client(
                llm_provider, llm_api_key, models=models, **dict(llm_options or {})
            )
        except ValueError:
            known = ", ".join(LLM_KEY_VARS)
            raise MissingSetup(f"unknown LLM provider {llm_provider!r} (known: {known})") from None
    if search is None:
        if not search_provider or not search_api_key:
            raise MissingSetup(
                "build_registry needs `search` or `search_provider` and `search_api_key`"
            )
        from secondread.providers.search import make_search_client

        search = make_search_client(search_provider, search_api_key, proxy=search_proxy)
    if fetcher is None:
        from secondread.providers.fetch import HttpFetcher

        fetcher = HttpFetcher()
    if review_cache:
        provider = search_provider or type(search).__name__
        search = CachingSearchClient(
            search,
            os.path.join(review_cache, "search"),
            provider=provider,
            ttl_hours=search_cache_hours,
        )
        fetcher = CachingFetcher(
            fetcher, os.path.join(review_cache, "pages"), ttl_hours=search_cache_hours
        )
    chosen = list(agents) if agents is not None else default_agents()
    return AgentRegistry.of(
        chosen,
        llm=llm,
        search=search,
        fetcher=fetcher,
        words_per_deep_claim=words_per_deep_claim,
    )


def build_registry_from_env(env: Mapping[str, str] | None = None) -> AgentRegistry:
    """The real registry wired from environment variables (default ``os.environ``).

    Raises ``MissingSetup`` with the names of missing variables when no LLM
    key or no search key is set.
    """
    config = resolve_env_config(env)
    overrides: dict[ModelTier | str, str] = {tier.value: m for tier, m in config.models.items()}
    registry = build_registry(
        llm_provider=config.llm_provider,
        llm_api_key=config.llm_api_key,
        search_provider=config.search_provider,
        search_api_key=config.search_api_key,
        models=overrides or None,
        agents=default_agents(
            advocate_tier=config.advocate_tier,
            memory_first=config.memory_first,
            check_citations=config.check_citations,
            extraction_cache=config.extraction_cache,
            claim_reuse=config.claim_reuse,
            review_cache=config.review_cache,
            verdict_cache_hours=config.verdict_cache_hours,
        ),
        words_per_deep_claim=WORDS_PER_DEEP_CLAIM if config.deep_by_length else None,
        search_proxy=config.search_proxy,
        review_cache=config.review_cache,
        search_cache_hours=config.search_cache_hours,
        llm_options={
            "cache_prompts": config.cache_prompts,
            "tag_effort": {tag: config.assess_effort for tag in ASSESS_TAGS},
            "tag_tiers": {tag: ModelTier.CHEAP for tag in config.cheap_prompts},
        },
    )
    if config.search_proxy and config.search_provider == "anthropic":
        log.warning(
            "%s is set but applies only to Tavily, Brave and Exa search; "
            "Anthropic search does not use it",
            SEARCH_PROXY_ENV,
        )
    log.info(
        "registry built: llm=%s search=%s search_proxy=%s review_cache=%s agents=%d",
        config.llm_provider,
        config.search_provider,
        "on" if config.search_proxy else "off",
        "on" if config.review_cache else "off",
        len(registry.agents),
    )
    return registry


async def aclose_registry(registry: AgentRegistry) -> None:
    """Close the registry's LLM, search and fetch clients if they have ``aclose``.

    Errors while closing are logged (type only) and ignored.
    """
    seen: set[int] = set()
    for client in (registry.llm, registry.search, registry.fetcher):
        if id(client) in seen:
            continue
        seen.add(id(client))
        close = getattr(client, "aclose", None)
        if not callable(close):
            continue
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            log.debug("closing %s failed: %s", type(client).__name__, type(exc).__name__)
