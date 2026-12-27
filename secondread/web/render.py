"""The report as an HTML fragment for the page: a short summary, then the details.

Autoescaped, like the email renderer, and styled by the page's own stylesheet:
no inline styles or scripts, so the page's content security policy can forbid both.
The summary is cut from the findings themselves, so it costs no model call and
cannot say anything the report does not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

from jinja2 import Environment, PackageLoader, StrictUndefined, Template

from secondread.contracts import Document, Report
from secondread.report.view import (
    ORIGINALITY_DISCLAIMER,
    UNVERIFIED_NOTE,
    FindingView,
    ReportView,
    build_view,
    one_line,
)

MAX_POINT_CHARS = 180
MAX_SUMMARY_QUOTE_CHARS = 110
MIN_POINT_CHARS = 60
"""A shorter first sentence rarely makes sense alone, so the next one comes with it."""
MAX_SUMMARY_LINES = 3
"""Lines shown per section, except "Must fix", which is always shown whole."""

STOCK_LEADS = (
    "Retrieved evidence contradicts this claim.",
    "Retrieved sources do not back this claim as written.",
    "Could not confirm this claim from retrieved sources.",
)
"""Openings the fact-checker puts on every finding of a kind. The label already says it."""
STOCK_SUGGESTIONS = ("Check this against the sources, then correct or soften it.",)

_SOURCE_REF = re.compile(r" ?\(E\d+(?:, ?E\d+)*\)")
"""The devil's advocate's own numbering of its sources, which the page does not show."""
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"'”’]?\s+(?=[\"'“‘]?[^\W\d_a-z])")


@dataclass(frozen=True)
class SummaryLine:
    anchor: str
    """The id of the full finding further down the page."""
    label: str
    quote: str
    point: str


@dataclass(frozen=True)
class SummarySection:
    title: str
    anchor: str
    lines: list[SummaryLine]
    more: int


@cache
def _template() -> Template:
    return Environment(
        loader=PackageLoader("secondread.web", "templates"),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    ).get_template("report.html.j2")


def first_point(message: str) -> str:
    """The opening of ``message``, one or two sentences, without the stock lead."""
    text = _SOURCE_REF.sub("", message).strip()
    for lead in STOCK_LEADS:
        text = text.removeprefix(lead).strip() or text
    ends = (m.start() for m in _SENTENCE_END.finditer(text))
    return _clip(text[: next((e for e in ends if e >= MIN_POINT_CHARS), len(text))])


def _clip(text: str) -> str:
    """At most ``MAX_POINT_CHARS``, cut between words."""
    flat = one_line(text)
    if len(flat) <= MAX_POINT_CHARS:
        return flat
    return flat[:MAX_POINT_CHARS].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def _finding_point(finding: FindingView) -> str:
    if finding.heuristic:
        return "Possible match with text online."
    if finding.suggestion and finding.suggestion not in STOCK_SUGGESTIONS:
        return _clip(finding.suggestion)
    return first_point(finding.message)


def summarize(view: ReportView) -> list[SummarySection]:
    """One or two lines per finding, in the order of the details below them."""

    def findings(items: list[FindingView]) -> list[tuple[str, str]]:
        return [(f.quote or "", _finding_point(f)) for f in items]

    rows = [
        ("Must fix", "must-fix", findings(view.must_fix)),
        ("Could not verify", "unverified", findings(view.unverified)),
        (
            "Strongest counter-case",
            "counter",
            [
                (next((t.text for t in r.targets if t.text), ""), first_point(r.argument))
                for r in view.counter_case
            ],
        ),
        ("Should fix", "should-fix", findings(view.should_fix)),
        ("Polish", "polish", findings([i for g in view.polish for i in g.items])),
        ("Originality notes", "originality", findings(view.originality)),
    ]
    sections = []
    for title, anchor, points in rows:
        whole = anchor == "must-fix"
        shown = points if whole else points[:MAX_SUMMARY_LINES]
        if points:
            lines = [
                SummaryLine(
                    anchor=f"{anchor}-{n}",
                    label=view.must_fix[n - 1].severity.capitalize()
                    if anchor == "must-fix"
                    else "",
                    quote=one_line(quote, MAX_SUMMARY_QUOTE_CHARS),
                    point=point,
                )
                for n, (quote, point) in enumerate(shown, 1)
            ]
            sections.append(SummarySection(title, anchor, lines, len(points) - len(lines)))
    return sections


def render_view(view: ReportView) -> str:
    return _template().render(
        view=view,
        summary=summarize(view),
        unverified_note=UNVERIFIED_NOTE,
        disclaimer=ORIGINALITY_DISCLAIMER,
    )


def render_fragment(report: Report, document: Document) -> str:
    return render_view(build_view(report, document if report.document_id == document.id else None))
