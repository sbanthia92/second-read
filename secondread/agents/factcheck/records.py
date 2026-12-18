"""Official records for CVE IDs and RFC numbers.

A claim that names a CVE ID or an RFC number is checked against the official
record first: NVD's public CVE API for CVEs, the RFC Editor's metadata for
RFCs. IDs are found with a regex (no model call), records are fetched through
the review's fetcher (SSRF guard and page cache included) and rendered as a
few plain lines the assessment can quote. Only the two hosts below are ever
requested. Record text is untrusted data like any fetched page.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

NVD_API_HOST = "services.nvd.nist.gov"
NVD_PAGE_HOST = "nvd.nist.gov"
RFC_HOST = "www.rfc-editor.org"
RECORD_HOSTS = frozenset({NVD_API_HOST, RFC_HOST})
"""The only hosts a record lookup requests."""

MAX_RECORDS_PER_CLAIM = 2
MAX_LINE_CHARS = 400
MAX_AFFECTED = 12
MAX_SCORES = 4

_CVE = re.compile(r"\bCVE-(\d{4})-(\d{4,7})\b", re.IGNORECASE)
_RFC = re.compile(r"\bRFC[\s-]?(\d{1,5})\b", re.IGNORECASE)


class RecordKind(StrEnum):
    CVE = "cve"
    RFC = "rfc"


@dataclass(frozen=True)
class RecordRef:
    """One CVE ID or RFC number named in a claim."""

    kind: RecordKind
    id: str
    """Canonical form: ``CVE-2024-3094`` or ``RFC 9110``."""
    number: str = ""
    """The RFC number without leading zeros (RFCs only)."""

    @property
    def api_url(self) -> str:
        """Where the record is fetched from."""
        if self.kind is RecordKind.CVE:
            return f"https://{NVD_API_HOST}/rest/json/cves/2.0?cveId={self.id}"
        return f"https://{RFC_HOST}/rfc/rfc{self.number}.json"

    @property
    def page_url(self) -> str:
        """The human-readable page cited as evidence."""
        if self.kind is RecordKind.CVE:
            return f"https://{NVD_PAGE_HOST}/vuln/detail/{self.id}"
        return f"https://{RFC_HOST}/info/rfc{self.number}"

    @property
    def registry(self) -> str:
        return "NVD" if self.kind is RecordKind.CVE else "the RFC Editor"


@dataclass(frozen=True)
class Record:
    """A record that exists: its title and the lines shown to the assessment."""

    ref: RecordRef
    title: str
    lines: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


class RecordNotFound(Exception):
    """The registry answered, and it has no record with this ID."""


class RecordUnreadable(Exception):
    """The registry's answer could not be read as a record."""


def find_record_refs(text: str) -> list[RecordRef]:
    """CVE IDs and RFC numbers named in ``text``, in order, deduplicated, capped."""
    found: list[tuple[int, RecordRef]] = []
    for m in _CVE.finditer(text):
        found.append((m.start(), RecordRef(RecordKind.CVE, f"CVE-{m.group(1)}-{m.group(2)}")))
    for m in _RFC.finditer(text):
        number = str(int(m.group(1)))
        if number == "0":
            continue
        found.append((m.start(), RecordRef(RecordKind.RFC, f"RFC {number}", number)))
    refs: list[RecordRef] = []
    for _pos, ref in sorted(found, key=lambda item: item[0]):
        if ref not in refs:
            refs.append(ref)
    return refs[:MAX_RECORDS_PER_CLAIM]


def _clip(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_LINE_CHARS else text[: MAX_LINE_CHARS - 1] + "…"


def _sentence(text: str) -> str:
    text = _clip(text)
    return text if text.endswith((".", "…", "!", "?")) else text + "."


def _load(body: str) -> Any:
    try:
        return json.loads(body)
    except ValueError as exc:
        raise RecordUnreadable("not JSON") from exc


def parse_record(ref: RecordRef, body: str) -> Record:
    """Render the registry's JSON answer for ``ref``.

    Raises ``RecordNotFound`` when the registry says the ID does not exist,
    ``RecordUnreadable`` when the answer is not a record.
    """
    data = _load(body)
    if not isinstance(data, dict):
        raise RecordUnreadable("unexpected shape")
    if ref.kind is RecordKind.CVE:
        return _parse_cve(ref, data)
    return _parse_rfc(ref, data)


# -- NVD -----------------------------------------------------------------------


def _cpe_product(criteria: str) -> str:
    parts = criteria.split(":")
    if len(parts) < 6:
        return criteria
    vendor, product, version = parts[3], parts[4], parts[5]
    name = " ".join(p.replace("_", " ") for p in (vendor, product) if p and p != "*")
    return name if version in {"*", "-", ""} else f"{name} {version}"


def _affected(cve: dict[str, Any]) -> list[str]:
    items: list[str] = []
    for config in cve.get("configurations") or []:
        for node in (config or {}).get("nodes") or []:
            for match in (node or {}).get("cpeMatch") or []:
                if not isinstance(match, dict) or not match.get("vulnerable"):
                    continue
                item = _cpe_product(str(match.get("criteria", "")))
                bounds = [
                    f"from {match['versionStartIncluding']}"
                    if match.get("versionStartIncluding")
                    else "",
                    f"after {match['versionStartExcluding']}"
                    if match.get("versionStartExcluding")
                    else "",
                    f"up to {match['versionEndIncluding']}"
                    if match.get("versionEndIncluding")
                    else "",
                    f"before {match['versionEndExcluding']}"
                    if match.get("versionEndExcluding")
                    else "",
                ]
                item = " ".join([item, *[b for b in bounds if b]])
                if item and item not in items:
                    items.append(item)
    return items


def _scores(cve: dict[str, Any]) -> list[str]:
    metrics = cve.get("metrics") or {}
    lines: list[str] = []
    for key in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        for metric in metrics.get(key) or []:
            if not isinstance(metric, dict):
                continue
            data = metric.get("cvssData") or {}
            score = data.get("baseScore")
            if score is None:
                continue
            severity = data.get("baseSeverity") or metric.get("baseSeverity") or ""
            version = data.get("version") or key.removeprefix("cvssMetricV")
            line = f"CVSS {version} base score: {score}"
            if severity:
                line += f" ({severity})"
            if metric.get("source"):
                line += f", scored by {metric['source']}"
            if metric.get("type"):
                line += f" ({str(metric['type']).lower()})"
            lines.append(_sentence(line))
    return lines[:MAX_SCORES]


def _parse_cve(ref: RecordRef, data: dict[str, Any]) -> Record:
    if data.get("totalResults") == 0:
        raise RecordNotFound(ref.id)
    vulns = data.get("vulnerabilities")
    if not isinstance(vulns, list) or not vulns or not isinstance(vulns[0], dict):
        raise RecordUnreadable("no vulnerabilities list")
    cve = vulns[0].get("cve")
    if not isinstance(cve, dict) or str(cve.get("id", "")).upper() != ref.id.upper():
        raise RecordUnreadable("record does not match the ID")
    lines = [f"{ref.id} (National Vulnerability Database record)."]
    if cve.get("published"):
        lines.append(f"Published: {str(cve['published'])[:10]}.")
    if cve.get("vulnStatus"):
        lines.append(_sentence(f"Status: {cve['vulnStatus']}"))
    for desc in cve.get("descriptions") or []:
        if isinstance(desc, dict) and desc.get("lang") == "en" and desc.get("value"):
            lines.append(_sentence(f"Description: {desc['value']}"))
            break
    lines.extend(_scores(cve))
    affected = _affected(cve)
    if affected:
        shown = "; ".join(affected[:MAX_AFFECTED])
        more = f" (and {len(affected) - MAX_AFFECTED} more)" if len(affected) > MAX_AFFECTED else ""
        lines.append(_sentence(f"Affected: {shown}{more}"))
    cwes = [
        str(d.get("value"))
        for w in cve.get("weaknesses") or []
        if isinstance(w, dict)
        for d in w.get("description") or []
        if isinstance(d, dict) and str(d.get("value", "")).startswith("CWE-")
    ]
    if cwes:
        lines.append(_sentence(f"Weakness: {', '.join(dict.fromkeys(cwes))}"))
    return Record(ref=ref, title=f"NVD - {ref.id}", lines=lines)


# -- RFC Editor ---------------------------------------------------------------


def _rfc_list(values: Any) -> str:
    if not isinstance(values, list):
        return ""
    names = []
    for value in values:
        m = re.fullmatch(r"RFC0*(\d+)", str(value).strip(), re.IGNORECASE)
        names.append(f"RFC {m.group(1)}" if m else str(value).strip())
    return ", ".join(n for n in names if n)


def _parse_rfc(ref: RecordRef, data: dict[str, Any]) -> Record:
    doc_id = str(data.get("doc_id", ""))
    m = re.fullmatch(r"RFC0*(\d+)", doc_id.strip(), re.IGNORECASE)
    if not m or m.group(1) != ref.number:
        raise RecordUnreadable("record does not match the number")
    title = _clip(data.get("title") or "")
    lines = [_sentence(f"{ref.id}: {title}" if title else ref.id)]
    if data.get("pub_date"):
        lines.append(_sentence(f"Published: {data['pub_date']}"))
    if data.get("status"):
        lines.append(_sentence(f"Status: {data['status']}"))
    obsoleted_by = _rfc_list(data.get("obsoleted_by"))
    lines.append(
        _sentence(f"Obsoleted by: {obsoleted_by}")
        if obsoleted_by
        else f"{ref.id} has not been obsoleted by a later RFC."
    )
    for label, key in (("Updated by", "updated_by"), ("Obsoletes", "obsoletes")):
        listed = _rfc_list(data.get(key))
        if listed:
            lines.append(_sentence(f"{label}: {listed}"))
    if data.get("abstract"):
        lines.append(_sentence(f"Abstract: {data['abstract']}"))
    return Record(ref=ref, title=f"{ref.id}: {title}" if title else ref.id, lines=lines)
