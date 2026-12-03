"""Model and search prices, for turning token counts into dollars.

Prices are US dollars per million tokens on the Anthropic API (first-party
rates). Cache writes are the 5-minute TTL rate (1.25x input). Thinking tokens
are billed as output and the API already counts them in ``output_tokens``.

A model missing from the table has no price: cost is reported as unknown,
never as $0. Models are matched by exact name, then by the longest table key
the name starts with, so dated snapshots (``claude-haiku-4-5-20251001``)
resolve to their family entry.
"""

from __future__ import annotations

from dataclasses import dataclass

PRICES_CHECKED = "2026-12-02"
"""When the table below was last checked against the published prices."""


@dataclass(frozen=True)
class ModelPrice:
    """Dollars per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float

    def cost(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float:
        """Dollars for the given token counts (``input_tokens`` excludes cache tokens)."""
        return (
            input_tokens * self.input
            + output_tokens * self.output
            + cache_read_tokens * self.cache_read
            + cache_write_tokens * self.cache_write
        ) / 1_000_000


MODEL_PRICES: dict[str, ModelPrice] = {
    # Defaults (see secondread/providers/llm/config.py).
    "claude-haiku-4-5": ModelPrice(input=1.00, output=5.00, cache_read=0.10, cache_write=1.25),
    "claude-sonnet-5-5": ModelPrice(input=2.00, output=10.00, cache_read=0.10, cache_write=2.50),
    "claude-opus-5-5": ModelPrice(input=4.00, output=20.00, cache_read=0.20, cache_write=5.00),
    # Common overrides.
    "claude-haiku-5-5": ModelPrice(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125),
    "claude-sonnet-5": ModelPrice(input=2.00, output=10.00, cache_read=0.20, cache_write=2.50),
    "claude-sonnet-4-6": ModelPrice(input=3.00, output=15.00, cache_read=0.30, cache_write=3.75),
    "claude-opus-5": ModelPrice(input=5.00, output=25.00, cache_read=0.50, cache_write=6.25),
    "claude-opus-4-8": ModelPrice(input=5.00, output=25.00, cache_read=0.50, cache_write=6.25),
}

SEARCH_PRICE_USD = 0.008
"""Estimated dollars per search call (Tavily basic search: one credit, pay as you go).

Search is billed to the search key, not the model key, and plans differ, so
this is an estimate used for budgets and eval cost, not a bill.
"""


def price_for(model: str) -> ModelPrice | None:
    """The price of ``model``, or None if the table does not know it."""
    if model in MODEL_PRICES:
        return MODEL_PRICES[model]
    matches = [key for key in MODEL_PRICES if model.startswith(key + "-")]
    if not matches:
        return None
    return MODEL_PRICES[max(matches, key=len)]
