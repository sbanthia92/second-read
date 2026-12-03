"""The live smoke run's summary and its PR comment.

``smoke_summary`` reduces an ``EvalResults`` to a few headline numbers per
pipeline (counts, not ratios, because three documents give small numbers).
``render_comment`` puts them in a markdown table next to a baseline summary
(the last smoke run on ``main``, committed as ``eval/smoke-baseline.json``).

Three documents catch large regressions only. A difference of one or two
facts between runs is within run-to-run noise.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from eval.dataset import DefectType
from eval.results import EvalResults
from eval.spend import run_cost

SMOKE_LIST = Path(__file__).parent / "smoke.txt"
SMOKE_BASELINE = Path(__file__).parent / "smoke-baseline.json"
COMMENT_MARKER = "<!-- second-read-eval-smoke -->"

# (key, label, higher_is_better)
ROWS: list[tuple[str, str, bool | None]] = [
    ("wrong_fact", "Wrong facts caught", True),
    ("unsupported", "Unsupported claims caught", True),
    ("weak_argument", "Weak arguments rebutted", True),
    ("false_alarms", "False alarms (true facts called wrong)", False),
    ("citation_support", "Citation support (judge)", True),
    ("cost_per_doc", "Cost per doc (model + search)", False),
    ("seconds_per_doc", "Seconds per doc", False),
]


def smoke_summary(results: EvalResults) -> dict[str, dict[str, Any]]:
    """Pipeline -> headline numbers. Counts are ``[caught, total]`` pairs."""
    out: dict[str, dict[str, Any]] = {}
    for pipeline in results.pipelines:
        scores = [s for s in results.scores if s.pipeline == pipeline and s.error is None]
        row: dict[str, Any] = {"docs": len(scores)}
        for t in (DefectType.WRONG_FACT, DefectType.UNSUPPORTED, DefectType.WEAK_ARGUMENT):
            outcomes = [o for s in scores for o in s.defects if o.type is t]
            row[t.value] = [sum(o.caught for o in outcomes), len(outcomes)]
        row["false_alarms"] = [
            sum(s.true_facts_flagged for s in scores),
            sum(s.true_facts for s in scores),
        ]
        judged = sum(s.citations_judged for s in scores)
        row["citation_support"] = (
            [sum(s.citations_supported for s in scores), judged] if judged else None
        )
        row["cost_per_doc"] = (
            statistics.fmean(run_cost(s.usage) for s in scores) if scores else None
        )
        row["seconds_per_doc"] = statistics.fmean(s.seconds for s in scores) if scores else None
        out[pipeline] = row
    return out


def _cell(key: str, value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, list):
        caught, total = value
        return f"{caught}/{total}"
    if key == "cost_per_doc":
        return f"${value:.2f}"
    return f"{value:.0f}"


def _number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, list):
        return float(value[0])
    return float(value)


def _delta(key: str, now: Any, before: Any) -> str:
    a, b = _number(now), _number(before)
    if a is None or b is None:
        return ""
    diff = a - b
    if abs(diff) < (0.005 if key == "cost_per_doc" else 0.5):
        return " (=)"
    if key == "cost_per_doc":
        return f" ({diff:+.2f})"
    return f" ({diff:+.0f})"


def render_comment(
    current: dict[str, dict[str, Any]],
    baseline: dict[str, Any] | None,
    *,
    spend_usd: float | None = None,
    partial: bool = False,
    run_url: str | None = None,
) -> str:
    """Markdown for the sticky PR comment."""
    base_rows: dict[str, dict[str, Any]] = (baseline or {}).get("pipelines", {})
    lines = [COMMENT_MARKER, "### Eval smoke run (3 documents x 1 repeat)", ""]
    pipelines = list(current)
    header = ["Metric"]
    for p in pipelines:
        header.append(p)
        if p in base_rows:
            header.append(f"{p} on main")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for key, label, _ in ROWS:
        cells = [label]
        for p in pipelines:
            now = current[p].get(key)
            cell = _cell(key, now)
            if p in base_rows:
                before = base_rows[p].get(key)
                cells.append(cell + _delta(key, now, before))
                cells.append(_cell(key, before))
            else:
                cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    notes = []
    if spend_usd is not None:
        notes.append(f"Spent ${spend_usd:.2f} (cap $10).")
    if partial:
        notes.append("**Partial:** later documents were skipped to stay under the cap.")
    if baseline:
        notes.append(f"Baseline: {baseline.get('source', 'main')}.")
    else:
        notes.append("No baseline on file (`eval/smoke-baseline.json`).")
    notes.append(
        "Advisory only. Three documents catch large regressions; a difference of one or "
        "two items is within run-to-run noise."
    )
    if run_url:
        notes.append(f"[Workflow run and saved reports]({run_url}).")
    lines.append(" ".join(notes))
    return "\n".join(lines) + "\n"


def load_results(path: Path) -> EvalResults:
    return EvalResults.model_validate_json(path.read_text(encoding="utf-8"))


def baseline_payload(results: EvalResults, source: str) -> dict[str, Any]:
    """What ``eval/smoke-baseline.json`` holds: a summary plus where it came from."""
    return {"source": source, "pipelines": smoke_summary(results)}


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
