"""A dollar cap for eval runs.

``SpendCap`` counts what each finished run cost (model tokens priced per model
from the report's ``Usage.lines``, plus an estimate per search call) and what
the judge spent (through a ``MeteredLLM``). Before a run starts the harness
asks it to ``reserve`` that run: if the spend so far, plus the runs already in
flight, plus an estimate for this one would cross the cap, the run is skipped
and counted, and the results are marked ``partial``.

The estimate for a run is the mean cost of the same pipeline's finished runs
(plus the judge's mean cost per run), or ``first_estimate`` before any has
finished. Unpriced models count at their known cost, so a cap on a pipeline
whose model has no price is a cap on search spend only.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from pydantic import BaseModel

from secondread.contracts import LLMClient, LLMResponse, Message, ModelTier, Usage
from secondread.contracts.pricing import SEARCH_PRICE_USD

DEFAULT_FIRST_ESTIMATE = 1.50
"""Assumed dollars for a pipeline's first document (a full review, judged)."""


def run_cost(usage: Usage, search_price: float = SEARCH_PRICE_USD) -> float:
    """Dollars for one run: known model cost plus estimated search cost."""
    return usage.known_cost_usd + usage.search_calls * search_price


class MeteredLLM:
    """``LLMClient`` wrapper that adds up the usage of every call it makes."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.usage = Usage()

    async def complete(
        self,
        messages: list[Message],
        *,
        schema: type[BaseModel] | None = None,
        model_tier: ModelTier,
        tag: str = "",
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        response = await self.inner.complete(
            messages,
            schema=schema,
            model_tier=model_tier,
            tag=tag,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self.usage = self.usage + response.usage
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class SpendCap:
    """Tracks dollars spent by an eval run against ``cap``."""

    def __init__(
        self,
        cap: float,
        *,
        first_estimate: float = DEFAULT_FIRST_ESTIMATE,
        meters: list[MeteredLLM] | None = None,
        search_price: float = SEARCH_PRICE_USD,
    ) -> None:
        if cap <= 0:
            raise ValueError("the spend cap must be positive")
        self.cap = cap
        self.first_estimate = first_estimate
        self.meters = list(meters or [])
        self.search_price = search_price
        self.runs: dict[str, list[float]] = defaultdict(list)
        self.in_flight: dict[str, list[float]] = defaultdict(list)
        self.skipped = 0

    @property
    def judge_spent(self) -> float:
        return sum(run_cost(m.usage, self.search_price) for m in self.meters)

    @property
    def spent(self) -> float:
        """Dollars spent so far by finished runs and the judge."""
        return sum(sum(costs) for costs in self.runs.values()) + self.judge_spent

    def estimate(self, pipeline: str) -> float:
        """Expected dollars for the next run of ``pipeline``."""
        done = self.runs.get(pipeline)
        if not done:
            return self.first_estimate
        finished = sum(len(costs) for costs in self.runs.values())
        judge_per_run = self.judge_spent / finished if finished else 0.0
        return sum(done) / len(done) + judge_per_run

    def reserve(self, pipeline: str) -> bool:
        """True (and the run is counted as in flight) if it fits under the cap."""
        estimate = self.estimate(pipeline)
        pending = sum(sum(costs) for costs in self.in_flight.values())
        if self.spent + pending + estimate > self.cap:
            self.skipped += 1
            return False
        self.in_flight[pipeline].append(estimate)
        return True

    def release(self, pipeline: str) -> None:
        """The reserved run has ended (finished or failed)."""
        if self.in_flight[pipeline]:
            self.in_flight[pipeline].pop(0)

    def record(self, pipeline: str, usage: Usage) -> None:
        """A run of ``pipeline`` finished with this usage."""
        self.runs[pipeline].append(run_cost(usage, self.search_price))
