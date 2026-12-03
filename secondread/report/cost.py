"""Where a review's money went: plain-text tables over ``Usage.lines``.

Used by ``secondread review --cost-breakdown`` and the eval results. Prices
come from ``secondread.contracts.pricing``; a model with no price shows as
``?`` and the total says it is a lower bound.
"""

from __future__ import annotations

from collections.abc import Iterable

from secondread.contracts import Usage, UsageLine
from secondread.contracts.pricing import PRICES_CHECKED


def _money(value: float | None) -> str:
    return "?" if value is None else f"${value:.4f}"


def _sum_cost(lines: Iterable[UsageLine]) -> float | None:
    total = 0.0
    for line in lines:
        cost = line.cost_usd
        if cost is None:
            return None
        total += cost
    return total


def top_tags(usage: Usage, n: int = 5) -> list[tuple[str, float]]:
    """The ``n`` prompt tags with the highest known cost, most expensive first."""
    costs = {
        tag: sum(line.cost_usd or 0.0 for line in lines) for tag, lines in usage.by("tag").items()
    }
    return sorted(costs.items(), key=lambda kv: -kv[1])[:n]


def cost_breakdown(usage: Usage) -> str:
    """A table by agent and prompt tag, then by model, then the total."""
    rows: list[tuple[str, ...]] = []
    for agent, agent_lines in usage.by("agent").items():
        for tag, tag_lines in Usage(lines=agent_lines).by("tag").items():
            rows.append(
                (
                    agent,
                    tag,
                    ", ".join(dict.fromkeys(line.model for line in tag_lines)),
                    str(sum(line.calls for line in tag_lines)),
                    f"{sum(line.input_tokens for line in tag_lines):,}",
                    f"{sum(ln.cache_read_tokens + ln.cache_write_tokens for ln in tag_lines):,}",
                    f"{sum(line.output_tokens for line in tag_lines):,}",
                    _money(_sum_cost(tag_lines)),
                )
            )
    rows.sort(key=lambda r: (r[0], r[1]))
    header = ("agent", "tag", "model", "calls", "input", "cache", "output", "cost")
    out = [_table(header, rows), ""]
    model_rows: list[tuple[str, ...]] = [
        (
            model,
            str(sum(line.calls for line in lines)),
            _money(_sum_cost(lines)),
        )
        for model, lines in usage.by("model").items()
    ]
    out.append(_table(("model", "calls", "cost"), model_rows))
    out.append("")
    total = usage.cost_usd
    if total is not None:
        out.append(f"Total model cost: ${total:.4f} (prices checked {PRICES_CHECKED})")
    else:
        missing = ", ".join(usage.unpriced_models) or "calls without a breakdown"
        out.append(
            f"Total model cost: at least ${usage.known_cost_usd:.4f}; "
            f"no price for {missing} (prices checked {PRICES_CHECKED})"
        )
    out.append(f"Search calls: {usage.search_calls} (billed to the search key)")
    return "\n".join(out) + "\n"


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(header)
    ]
    lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths, strict=True))]
    lines.append("  ".join("-" * w for w in widths))
    lines.extend("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows)
    return "\n".join(line.rstrip() for line in lines)
