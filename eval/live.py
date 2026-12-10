"""Live wiring for the eval harness: the real pipeline and LLM, keys from ``.env``.

Usage::

    uv run python -m eval run -p baseline -p full=eval.live:full \\
        --llm eval.live:make_llm --judge --docs 01-leicester-money

``make_llm`` returns the configured LLM client (for the baseline and the
judge); ``full`` is the real ``run_review`` on agents and providers built by
``secondread.registry.build_registry_from_env``. Variables already set in the
environment win over ``.env``. Keys are never printed.

Evals reuse extracted claims: unless ``SECONDREAD_EXTRACTION_CACHE`` is set,
the whole-draft extraction cache is on in ``eval/results/extraction-cache``, so
repeats and re-runs of an unchanged document skip the extractor. Sentence-level
claim reuse is off. ``eval run --fresh-extraction`` (or
``SECONDREAD_EVAL_FRESH_EXTRACTION=1``) turns both off, for measuring the
extractor itself. The review cache (searches, pages and verdicts) is off in
evals unless ``SECONDREAD_REVIEW_CACHE`` is set, so repeats measure fresh
research. The product default is unchanged.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping
from pathlib import Path

from secondread.cli.envfile import load_env_file
from secondread.contracts import Document, LLMClient, Profile, ProgressCallback, Report
from secondread.orchestrator import AgentRegistry
from secondread.pipeline import run_review
from secondread.registry import (
    CLAIM_REUSE_ENV,
    EXTRACTION_CACHE_ENV,
    REVIEW_CACHE_ENV,
    build_registry_from_env,
)

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

FRESH_EXTRACTION_ENV = "SECONDREAD_EVAL_FRESH_EXTRACTION"
"""Set (``1``) to extract claims afresh in every eval run: no caches."""

EVAL_EXTRACTION_CACHE = Path(__file__).resolve().parent / "results" / "extraction-cache"
"""Default whole-draft extraction cache for evals (gitignored)."""


def apply_eval_defaults(environ: MutableMapping[str, str] = os.environ) -> None:
    """Turn the eval's extraction caching on (or, when asked, both caches off).

    A value already set for ``SECONDREAD_EXTRACTION_CACHE``,
    ``SECONDREAD_CLAIM_REUSE`` or ``SECONDREAD_REVIEW_CACHE`` wins, except under
    ``--fresh-extraction``.
    """
    if (environ.get(FRESH_EXTRACTION_ENV) or "").strip().lower() in {"1", "on", "true", "yes"}:
        environ[EXTRACTION_CACHE_ENV] = "off"
        environ[CLAIM_REUSE_ENV] = "off"
        environ[REVIEW_CACHE_ENV] = "off"
        return
    if not (environ.get(REVIEW_CACHE_ENV) or "").strip():
        environ[REVIEW_CACHE_ENV] = "off"
    if not (environ.get(EXTRACTION_CACHE_ENV) or "").strip():
        environ[EXTRACTION_CACHE_ENV] = str(EVAL_EXTRACTION_CACHE)
    if not (environ.get(CLAIM_REUSE_ENV) or "").strip():
        environ[CLAIM_REUSE_ENV] = "off"


def load_env(path: Path = ENV_FILE) -> None:
    """Fill unset (or blank) environment variables from ``path`` if it exists."""
    if not path.is_file():
        return
    for key, value in load_env_file(path).items():
        if value and not os.environ.get(key):
            os.environ[key] = value


def make_llm() -> LLMClient:
    """The configured LLM client, for the baseline reviewer and the judge."""
    load_env()
    return build_registry_from_env().llm


class LivePipeline:
    """``ReviewPipeline`` running the real review; the registry is built once, lazily."""

    def __init__(self) -> None:
        self._registry: AgentRegistry | None = None

    def registry(self) -> AgentRegistry:
        """The real registry (built on first use)."""
        if self._registry is None:
            load_env()
            apply_eval_defaults()
            self._registry = build_registry_from_env()
        return self._registry

    async def __call__(
        self, doc: Document, profile: Profile, on_progress: ProgressCallback
    ) -> Report:
        return await run_review(doc, profile, on_progress, registry=self.registry())


full = LivePipeline()
"""The full pipeline, as ``-p full=eval.live:full``."""
