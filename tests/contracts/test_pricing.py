"""Price table and dollar cost of ``Usage``."""

from __future__ import annotations

import re

import pytest

from secondread.contracts import Usage, UsageLine
from secondread.contracts.pricing import MODEL_PRICES, PRICES_CHECKED, price_for
from secondread.providers.llm.config import DEFAULT_ANTHROPIC_MODELS


def test_checked_date_is_recorded() -> None:
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", PRICES_CHECKED)


@pytest.mark.parametrize("model", list(DEFAULT_ANTHROPIC_MODELS.values()))
def test_every_default_tier_has_a_price(model: str) -> None:
    assert price_for(model) is not None


@pytest.mark.parametrize(
    ("model", "inp", "out"),
    [
        ("claude-haiku-4-5-20251001", 1.00, 5.00),  # cheap tier, dated snapshot
        ("claude-sonnet-5-5", 2.00, 10.00),  # mid tier
        ("claude-opus-5-5", 4.00, 20.00),  # strong tier
    ],
)
def test_tier_prices(model: str, inp: float, out: float) -> None:
    price = price_for(model)
    assert price is not None
    assert (price.input, price.output) == (inp, out)
    assert price.cache_write == pytest.approx(inp * 1.25)


def test_longest_prefix_wins() -> None:
    assert price_for("claude-sonnet-5-5-20261001") is MODEL_PRICES["claude-sonnet-5-5"]
    assert price_for("claude-sonnet-5-20260601") is MODEL_PRICES["claude-sonnet-5"]


def test_unknown_model_has_no_price() -> None:
    assert price_for("gpt-5.4") is None
    assert price_for("claude-sonnet") is None


def _line(model: str, tag: str = "factcheck.judge", **kw: int) -> UsageLine:
    return UsageLine.for_call(tag=tag, model=model, tier="mid", **kw)


def test_unknown_model_cost_is_unknown_not_zero() -> None:
    usage = Usage.from_line(_line("fake-mid", input_tokens=100, output_tokens=10))
    assert usage.cost_usd is None
    assert usage.unpriced_models == ["fake-mid"]
    assert usage.known_cost_usd == 0.0


def test_mixed_known_and_unknown() -> None:
    usage = Usage.from_line(_line("claude-sonnet-5-5", output_tokens=1_000_000)) + Usage.from_line(
        _line("mystery-model", output_tokens=5)
    )
    assert usage.cost_usd is None
    assert usage.known_cost_usd == pytest.approx(10.0)


def test_calls_without_lines_are_not_priced() -> None:
    # Totals with no breakdown (an old saved report) cannot be priced.
    assert Usage(input_tokens=10, output_tokens=5, llm_calls=1).cost_usd is None
    # No model calls at all costs nothing.
    assert Usage(search_calls=3).cost_usd == 0.0


def test_lines_merge_by_key_and_totals_add_up() -> None:
    a = Usage.from_line(_line("claude-sonnet-5-5", input_tokens=10, cache_read_tokens=5))
    b = Usage.from_line(_line("claude-sonnet-5-5", input_tokens=20, output_tokens=7))
    c = Usage.from_line(_line("claude-opus-5-5", tag="devils_advocate.rebut", output_tokens=1))
    total = a + b + c + Usage(search_calls=2)
    assert len(total.lines) == 2
    judge = total.lines[0]
    assert (judge.calls, judge.input_tokens, judge.cache_read_tokens) == (2, 30, 5)
    assert total.input_tokens == sum(line.all_input_tokens for line in total.lines) == 35
    assert total.output_tokens == sum(line.output_tokens for line in total.lines) == 8
    assert total.llm_calls == 3
    assert set(total.by("agent")) == {"factcheck", "devils_advocate"}


def test_usage_round_trips_through_json() -> None:
    usage = Usage.from_line(_line("claude-sonnet-5-5", input_tokens=3))
    assert Usage.model_validate_json(usage.model_dump_json()) == usage
