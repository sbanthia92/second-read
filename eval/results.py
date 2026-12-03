"""Aggregate ``DocScore``s into per-pipeline metrics and render the table.

Metrics are **pooled per run**: for one pipeline and one repeat, counts are
summed over all documents (micro-average), giving one value per metric per
repeat. The table reports the mean and sample standard deviation across
repeats (the design doc runs each document 3 times). A metric with no
denominator (e.g. no judge, or no conflict triggered) is ``None`` and shown
as ``n/a``.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from eval.dataset import RECALL_TYPES, DefectType
from eval.diagnose import ALERTED_STAGES, MissStage
from eval.metrics import ConflictStatus, DefectOutcome, DocScore
from secondread.contracts import Usage, utcnow
from secondread.report.cost import top_tags

RATIO = "ratio"
SCORE = "score"
COUNT = "count"
DOLLARS = "dollars"

METRICS: list[tuple[str, str, str]] = [
    *[(f"recall.{t.value}", f"Recall: {t.value}", RATIO) for t in RECALL_TYPES],
    ("recall.overall", "Recall: overall", RATIO),
    ("recall.needs_source", "Recall: wrong facts that need a source", RATIO),
    ("recall.wrong_fact_sourced", "Wrong facts caught with a cited source", RATIO),
    ("recall.wrong_fact_flagged", "Wrong facts flagged at any level", RATIO),
    ("missed.not_extracted", "Missed wrong facts: never extracted", COUNT),
    ("missed.could_not_verify", "Missed wrong facts: could not verify", COUNT),
    ("missed.wrongly_verified", "Missed wrong facts: verified by mistake", COUNT),
    ("missed.over_cap", "Missed wrong facts: not checked (cap or budget)", COUNT),
    ("missed.other", "Missed wrong facts: other stage", COUNT),
    ("fact_findings_sourced", "Fact findings that cite a source", RATIO),
    ("false_alarm_rate", "False-alarm rate (true facts flagged)", RATIO),
    ("true_fact_verified_rate", "True facts verified", RATIO),
    ("precision", "Precision (matched + judge)", RATIO),
    ("precision_matched", "Precision (matched only)", RATIO),
    ("citation_validity", "Citation validity (judge)", RATIO),
    ("citation_wellformed", "Citations well-formed", RATIO),
    ("rebuttal_strength", "Rebuttal strength (1-5)", SCORE),
    ("conflict_accuracy", "Conflict-resolution accuracy", RATIO),
    ("conflicts_triggered", "Conflicts triggered", RATIO),
    ("cost_per_doc", "Model cost per doc ($)", DOLLARS),
    ("tokens_per_doc", "Tokens per doc", COUNT),
    ("search_calls_per_doc", "Search calls per doc", COUNT),
    ("llm_calls_per_doc", "LLM calls per doc", COUNT),
    ("seconds_per_doc", "Seconds per doc", SCORE),
    ("errors", "Failed runs", COUNT),
]
"""(key, label, kind) for every reported metric, in table order."""


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def run_metrics(scores: list[DocScore]) -> dict[str, float | None]:
    """Pooled metrics for one pipeline's scores in one repeat."""
    out: dict[str, float | None] = {}
    caught_all = total_all = 0
    for t in RECALL_TYPES:
        outcomes = [o for s in scores for o in s.defects if o.type is t]
        caught = sum(o.caught for o in outcomes)
        out[f"recall.{t.value}"] = _ratio(caught, len(outcomes))
        caught_all += caught
        total_all += len(outcomes)
    out["recall.overall"] = _ratio(caught_all, total_all)
    wrong = [o for s in scores for o in s.defects if o.type is DefectType.WRONG_FACT]
    hard = [o for o in wrong if o.needs_source]
    out["recall.needs_source"] = _ratio(sum(o.caught for o in hard), len(hard))
    out["recall.wrong_fact_sourced"] = _ratio(
        sum(o.caught and o.sourced for o in wrong), len(wrong)
    )
    out["recall.wrong_fact_flagged"] = _ratio(sum(o.flagged for o in wrong), len(wrong))
    out.update(miss_breakdown([o for o in wrong if not o.caught]))
    out["fact_findings_sourced"] = _ratio(
        sum(s.fact_items_sourced for s in scores), sum(s.fact_items for s in scores)
    )
    controls = sum(s.true_facts for s in scores)
    out["false_alarm_rate"] = _ratio(sum(s.false_alarms for s in scores), controls)
    out["true_fact_verified_rate"] = _ratio(sum(s.true_facts_verified for s in scores), controls)

    items = sum(s.items for s in scores)
    matched = sum(s.items_matched for s in scores)
    out["precision_matched"] = _ratio(matched, items)
    judged = all(s.judged for s in scores) and bool(scores)
    if judged:
        den = matched + sum(s.items_judged for s in scores)
        out["precision"] = _ratio(matched + sum(s.items_judged_real for s in scores), den)
        out["citation_validity"] = _ratio(
            sum(s.citations_supported for s in scores), sum(s.citations_judged for s in scores)
        )
    else:
        out["precision"] = None
        out["citation_validity"] = None
    out["citation_wellformed"] = _ratio(
        sum(s.citations_wellformed for s in scores), sum(s.citations for s in scores)
    )
    rebuttal_scores = [o.rebuttal_score for s in scores for o in s.defects if o.rebuttal_score]
    out["rebuttal_strength"] = statistics.fmean(rebuttal_scores) if rebuttal_scores else None

    conflicts = [c for s in scores for c in s.conflicts]
    resolved = sum(c.status is ConflictStatus.RESOLVED for c in conflicts)
    violated = sum(c.status is ConflictStatus.VIOLATED for c in conflicts)
    out["conflict_accuracy"] = _ratio(resolved, resolved + violated)
    out["conflicts_triggered"] = _ratio(resolved + violated, len(conflicts))

    n = len(scores)
    costs = [s.usage.cost_usd for s in scores if s.error is None]
    out["cost_per_doc"] = (
        statistics.fmean(c for c in costs if c is not None)
        if costs and all(c is not None for c in costs)
        else None
    )
    out["tokens_per_doc"] = _ratio(sum(s.usage.total_tokens for s in scores), n)
    out["search_calls_per_doc"] = _ratio(sum(s.usage.search_calls for s in scores), n)
    out["llm_calls_per_doc"] = _ratio(sum(s.usage.llm_calls for s in scores), n)
    out["seconds_per_doc"] = _ratio(sum(s.seconds for s in scores), n)
    out["errors"] = float(sum(s.error is not None for s in scores))
    return out


MISS_BUCKETS: dict[MissStage, str] = {
    MissStage.NOT_EXTRACTED: "missed.not_extracted",
    MissStage.COULD_NOT_VERIFY: "missed.could_not_verify",
    MissStage.JUDGED_VERIFIED: "missed.wrongly_verified",
    MissStage.NOT_CHECKED: "missed.over_cap",
}
"""Miss stages reported as their own row; every other stage counts as "other"."""


def miss_breakdown(missed: list[DefectOutcome]) -> dict[str, float | None]:
    """Missed wrong facts by stage. All None when a miss has no diagnosis (no ledger)."""
    keys = [*MISS_BUCKETS.values(), "missed.other"]
    if any(o.miss is None for o in missed):
        return dict.fromkeys(keys)
    counts: dict[str, float | None] = dict.fromkeys(keys, 0.0)
    for o in missed:
        assert o.miss is not None
        key = MISS_BUCKETS.get(o.miss.stage, "missed.other")
        counts[key] = (counts[key] or 0.0) + 1
    return counts


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score interval for ``k`` successes out of ``n`` (95% by default)."""
    if n <= 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def interval_counts(scores: list[DocScore]) -> dict[str, tuple[int, int]]:
    """Pooled (k, n) over every run of one pipeline, for the interval table."""
    ok = [s for s in scores if s.error is None]
    out: dict[str, tuple[int, int]] = {}
    for t in (DefectType.WRONG_FACT, DefectType.UNSUPPORTED):
        outcomes = [o for s in ok for o in s.defects if o.type is t]
        out[f"Recall: {t.value}"] = (sum(o.caught for o in outcomes), len(outcomes))
    recall = [o for s in ok for o in s.defects if o.type in RECALL_TYPES]
    out["Recall: overall"] = (sum(o.caught for o in recall), len(recall))
    out["False-alarm rate"] = (
        sum(s.false_alarms for s in ok),
        sum(s.true_facts for s in ok),
    )
    return out


def render_intervals(results: EvalResults) -> str:
    """Markdown: Wilson 95% intervals on recall and the false-alarm rate, pooled over runs."""
    lines = [
        "95% intervals (Wilson, pooled over all runs; overlapping intervals are not "
        "a real difference):",
        "",
    ]
    for pipeline in results.pipelines:
        counts = interval_counts([s for s in results.scores if s.pipeline == pipeline])
        parts = []
        for label, (k, n) in counts.items():
            ci = wilson(k, n)
            if ci is None:
                continue
            parts.append(f"{label} {k}/{n} = {k / n:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]")
        if parts:
            lines.append(f"- {pipeline}: " + "; ".join(parts) + ".")
    return "\n".join(lines) if len(lines) > 2 else ""


class Stat(BaseModel):
    """Mean and sample standard deviation of a metric across repeats."""

    model_config = ConfigDict(extra="forbid")

    mean: float | None
    stdev: float | None
    n: int
    """Repeats that had a value."""


def summarize(values: list[float | None]) -> Stat:
    """Mean ± stdev over the non-None values (stdev None with fewer than 2)."""
    present = [v for v in values if v is not None]
    if not present:
        return Stat(mean=None, stdev=None, n=0)
    stdev = statistics.stdev(present) if len(present) > 1 else None
    return Stat(mean=statistics.fmean(present), stdev=stdev, n=len(present))


class EvalResults(BaseModel):
    """Everything one harness invocation produced."""

    model_config = ConfigDict(extra="forbid")

    pipelines: list[str]
    doc_ids: list[str]
    repeats: int
    judged: bool
    started_at: datetime = Field(default_factory=utcnow)
    scores: list[DocScore] = Field(default_factory=list)
    aborted: str | None = None
    """Why the run stopped early (e.g. the provider rejected the key), if it did."""
    partial: bool = False
    """True when runs were skipped because the next one would cross the spend cap."""
    spend_usd: float | None = None
    """Dollars spent (model, estimated search, judge) when a spend cap was set."""
    max_cost_usd: float | None = None
    """The spend cap, if one was set."""
    judge_repeats: int | None = None
    """When set, only repeats below this number were judged; judged metrics
    (precision, citation validity, rebuttal strength) come from those alone."""

    def missed(self) -> dict[str, list[str]]:
        """Pipeline → ``doc:defect (type)`` for every seeded defect a run missed."""
        out: dict[str, list[str]] = {p: [] for p in self.pipelines}
        for s in self.scores:
            if s.error is not None:
                continue
            for o in s.defects:
                if not o.caught:
                    tag = ", needs source" if o.needs_source else ""
                    out.setdefault(s.pipeline, []).append(
                        f"{s.doc_id}:{o.defect_id} ({o.type.value}{tag}) r{s.repeat}"
                    )
        return out

    def miss_diagnoses(self) -> dict[str, list[str]]:
        """Pipeline → one line per missed fact defect saying where it got through.

        Each line reads ``doc:defect (type) rN: stage: "sentence" - detail``. Pipelines with no
        fact-checking ledger (the single-prompt baseline) have no lines.
        """
        out: dict[str, list[str]] = {p: [] for p in self.pipelines}
        for s in self.scores:
            if s.error is not None:
                continue
            for o in s.defects:
                if o.miss is not None:
                    out.setdefault(s.pipeline, []).append(
                        f"{s.doc_id}:{o.defect_id} ({o.type.value}) r{s.repeat}: "
                        f'{o.miss.stage.value}: "{o.miss.quote}" - {o.miss.detail}'
                    )
        return out

    def miss_stage_counts(self) -> dict[str, dict[str, int]]:
        """Pipeline → stage → how many missed fact defects got through there."""
        out: dict[str, dict[str, int]] = {}
        for s in self.scores:
            if s.error is not None:
                continue
            for o in s.defects:
                if o.miss is not None:
                    counts = out.setdefault(s.pipeline, {})
                    counts[o.miss.stage.value] = counts.get(o.miss.stage.value, 0) + 1
        return out

    def per_run(self) -> dict[str, list[dict[str, float | None]]]:
        """Pipeline → one metrics dict per repeat."""
        grouped: dict[tuple[str, int], list[DocScore]] = defaultdict(list)
        for s in self.scores:
            grouped[(s.pipeline, s.repeat)].append(s)
        return {
            p: [run_metrics(grouped[(p, r)]) for r in range(self.repeats) if grouped[(p, r)]]
            for p in self.pipelines
        }

    def summary(self) -> dict[str, dict[str, Stat]]:
        """Pipeline → metric key → ``Stat`` across repeats."""
        return {
            p: {key: summarize([run[key] for run in runs]) for key, _, _ in METRICS}
            for p, runs in self.per_run().items()
        }

    def table(self) -> str:
        """Markdown results table: one row per metric, one column per pipeline."""
        return render_table(self)


def _judge_caption(results: EvalResults) -> str:
    if not results.judged:
        return "off"
    if results.judge_repeats is not None and results.judge_repeats < results.repeats:
        n = results.judge_repeats
        return f"on for the first {n} repeat(s) only (judged metrics come from those)"
    return "on"


def render_costs(results: EvalResults, top: int = 5) -> str:
    """Markdown: model cost per document per pipeline, then the top prompt tags by spend.

    Empty when no run made a model call.
    """
    runs = [s for s in results.scores if s.error is None and s.usage.llm_calls]
    if not runs:
        return ""
    lines = ["Model cost per document:", ""]
    lines.append("| Pipeline | Document | Repeat | Cost | Tokens | Searches |")
    lines.append("|---|---|---|---|---|---|")
    for s in runs:
        cost = s.usage.cost_usd
        shown = f"${cost:.3f}" if cost is not None else f">= ${s.usage.known_cost_usd:.3f}"
        lines.append(
            f"| {s.pipeline} | {s.doc_id} | {s.repeat} | {shown} | "
            f"{s.usage.total_tokens:,} | {s.usage.search_calls} |"
        )
    total = sum(s.usage.known_cost_usd for s in runs)
    lines += ["", f"Total model cost: ${total:.2f}.", ""]
    for pipeline in results.pipelines:
        usage = Usage()
        for s in runs:
            if s.pipeline == pipeline:
                usage = usage + s.usage
        spenders = top_tags(usage, top)
        if not spenders:
            continue
        spend = usage.known_cost_usd or 1.0
        parts = ", ".join(f"{tag} ${cost:.3f} ({cost / spend:.0%})" for tag, cost in spenders)
        lines.append(f"- {pipeline} top {len(spenders)} prompt tags by spend: {parts}.")
    return "\n".join(lines).rstrip() + "\n"


def render_misses(results: EvalResults) -> str:
    """Markdown on why fact errors were missed: stage counts, then one line each.

    Empty when no pipeline has a fact-checking ledger to read.
    """
    counts = results.miss_stage_counts()
    details = results.miss_diagnoses()
    if not counts:
        return ""
    alerted = {s.value for s in ALERTED_STAGES}
    lines = ["Why fact errors were missed (by stage):", ""]
    for pipeline, by_stage in counts.items():
        total = sum(by_stage.values())
        parts = ", ".join(
            f"{stage.value}: {by_stage[stage.value]}"
            for stage in MissStage
            if stage.value in by_stage
        )
        alerted_n = sum(n for stage, n in by_stage.items() if stage in alerted)
        lines.append(f"- {pipeline}: {total} missed. {parts}.")
        lines.append(
            f"  Of these, {alerted_n} still flagged the sentence (could_not_verify or "
            "flagged_unsupported), so the author was alerted."
        )
    lines += ["", "Each miss:", ""]
    for pipeline, entries in details.items():
        for entry in entries:
            lines.append(f"- {pipeline} {entry}")
    return "\n".join(lines)


def _fmt(stat: Stat, kind: str) -> str:
    if stat.mean is None:
        return "n/a"
    if kind == DOLLARS:
        text = f"${stat.mean:.3f}"
        spread = f" ± {stat.stdev:.3f}" if stat.stdev is not None else ""
    elif kind in (RATIO, SCORE):
        text = f"{stat.mean:.2f}"
        spread = f" ± {stat.stdev:.2f}" if stat.stdev is not None else ""
    else:
        text = f"{stat.mean:,.0f}"
        spread = f" ± {stat.stdev:,.0f}" if stat.stdev is not None else ""
    return text + spread


def render_table(results: EvalResults) -> str:
    """Render ``results`` as a markdown table with a one-line caption."""
    summary = results.summary()
    header = ["Metric", *results.pipelines]
    rows = [
        [label, *(_fmt(summary[p][key], kind) for p in results.pipelines)]
        for key, label, kind in METRICS
    ]
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True)) + " |"

    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    caption = (
        f"{len(results.doc_ids)} documents x {results.repeats} repeat(s); "
        f"judge {_judge_caption(results)}; mean ± stdev across repeats."
    )
    if results.aborted:
        done = len(results.scores)
        caption += f" INCOMPLETE: stopped early after {done} run(s) ({results.aborted})."
    if results.spend_usd is not None:
        caption += f" Spent ${results.spend_usd:.2f}"
        if results.max_cost_usd is not None:
            caption += f" of a ${results.max_cost_usd:.2f} cap"
        caption += "."
    if results.partial:
        caption += " PARTIAL: later runs were skipped to stay under the spend cap."
    table = "\n".join([caption, "", line(header), sep, *(line(r) for r in rows)])
    intervals = render_intervals(results)
    return table + ("\n\n" + intervals if intervals else "")
