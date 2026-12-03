"""Check the LLM judge against hand labels.

``judge-sample`` writes a CSV of judge decisions (precision and citation
support) drawn from a judged run, with an empty ``human`` column. A person
fills in ``yes`` or ``no`` for each row. ``judge-agreement`` reads it back and
reports Cohen's kappa between the judge and the person, per kind and overall.

Below about 0.6 the judged metrics (precision, citation validity) should be
read as unreliable. The CSV holds document text and fetched excerpts, so keep
it out of version control (``eval/results/`` is gitignored).
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

from eval.results import EvalResults

KAPPA_RELIABLE = 0.6
"""Agreement below this marks the judged metrics as unreliable."""

FIELDS = ["row", "kind", "pipeline", "doc_id", "statement", "url", "excerpt", "judge", "human"]

_YES = {"yes", "y", "true", "1"}
_NO = {"no", "n", "false", "0"}


def sample_judgements(results: EvalResults, n: int = 30, seed: int = 0) -> list[dict[str, str]]:
    """Up to ``n`` judge decisions, split evenly between precision and citation."""
    by_kind: dict[str, list[dict[str, str]]] = {}
    for s in results.scores:
        for j in s.judgements:
            by_kind.setdefault(j.kind, []).append(
                {
                    "kind": j.kind,
                    "pipeline": s.pipeline,
                    "doc_id": s.doc_id,
                    "statement": j.statement,
                    "url": j.url,
                    "excerpt": j.excerpt,
                    "judge": "yes" if j.decision else "no",
                    "human": "",
                }
            )
    rng = random.Random(seed)
    kinds = sorted(by_kind)
    picked: list[dict[str, str]] = []
    for i, kind in enumerate(kinds):
        share = (n - len(picked)) // (len(kinds) - i)
        pool = by_kind[kind]
        picked.extend(rng.sample(pool, min(share, len(pool))))
    rng.shuffle(picked)
    for row, item in enumerate(picked, start=1):
        item["row"] = str(row)
    return picked


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _label(value: str) -> bool | None:
    v = value.strip().lower()
    if v in _YES:
        return True
    if v in _NO:
        return False
    return None


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """Cohen's kappa for two raters giving yes/no labels. None if undefined."""
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(a == b for a, b in pairs) / n
    yes_a = sum(a for a, _ in pairs) / n
    yes_b = sum(b for _, b in pairs) / n
    expected = yes_a * yes_b + (1 - yes_a) * (1 - yes_b)
    if expected >= 1.0:
        return 1.0 if observed == 1.0 else None
    return (observed - expected) / (1 - expected)


@dataclass(frozen=True)
class Agreement:
    kind: str
    labelled: int
    agree: int
    kappa: float | None

    @property
    def reliable(self) -> bool:
        return self.kappa is not None and self.kappa >= KAPPA_RELIABLE


def agreement(path: Path) -> list[Agreement]:
    """Kappa per kind and overall, over rows with both labels filled in."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    pairs: dict[str, list[tuple[bool, bool]]] = {}
    for row in rows:
        judge, human = _label(row.get("judge", "")), _label(row.get("human", ""))
        if judge is None or human is None:
            continue
        pairs.setdefault(row.get("kind", ""), []).append((judge, human))
    out = [
        Agreement(kind, len(p), sum(a == b for a, b in p), cohen_kappa(p))
        for kind, p in sorted(pairs.items())
    ]
    every = [pair for p in pairs.values() for pair in p]
    out.append(Agreement("overall", len(every), sum(a == b for a, b in every), cohen_kappa(every)))
    return out


def render_agreement(results: list[Agreement]) -> str:
    lines = [
        "| Kind | Labelled | Agree | Cohen's kappa | Reliable (>= 0.6) |",
        "|---|---|---|---|---|",
    ]
    for a in results:
        kappa = "n/a" if a.kappa is None else f"{a.kappa:.2f}"
        lines.append(
            f"| {a.kind} | {a.labelled} | {a.agree} | {kappa} | {'yes' if a.reliable else 'no'} |"
        )
    return "\n".join(lines) + "\n"
