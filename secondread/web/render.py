"""The report as an HTML fragment for the page.

Autoescaped, like the email renderer, and styled by the page's own stylesheet:
no inline styles or scripts, so the page's content security policy can forbid both.
"""

from __future__ import annotations

from functools import cache

from jinja2 import Environment, PackageLoader, StrictUndefined, Template

from secondread.contracts import Document, Report
from secondread.report.view import ORIGINALITY_DISCLAIMER, UNVERIFIED_NOTE, build_view


@cache
def _template() -> Template:
    return Environment(
        loader=PackageLoader("secondread.web", "templates"),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    ).get_template("report.html.j2")


def render_fragment(report: Report, document: Document) -> str:
    return _template().render(
        view=build_view(report, document if report.document_id == document.id else None),
        unverified_note=UNVERIFIED_NOTE,
        disclaimer=ORIGINALITY_DISCLAIMER,
    )
