"""Deterministic helpers for handling retrieved sources.

Everything here treats page text as untrusted data: it is searched, sliced
and quoted, never interpreted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from urllib.parse import urlsplit

from secondread.agents.factcheck.schemas import REPUTABLE_SOURCE_TYPES, SourceType, Stance
from secondread.contracts import Evidence, utcnow

MAX_PASSAGES = 5
"""Passages kept per page by ``find_in_page``."""

MAX_PASSAGE_CHARS = 400
MAX_EXCERPT_CHARS = 500

_WORD = re.compile(r"[a-z0-9][a-z0-9.,%-]*", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOPWORD_TEXT = (
    "a an and are as at be by for from has have in is it its of on or that the their "
    "there this to was were with than any other more most"
)
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())

_PRIMARY_HOST_SUFFIXES = (".gov", ".edu", ".int", ".mil")
_PRIMARY_HOSTS = frozenset(
    {"doi.org", "arxiv.org", "pubmed.ncbi.nlm.nih.gov", "data.worldbank.org", "sec.gov"}
)

_LOW_QUALITY_HOSTS = frozenset(
    {
        "facebook.com",
        "instagram.com",
        "youtube.com",
        "youtu.be",
        "tiktok.com",
        "x.com",
        "twitter.com",
        "reddit.com",
        "pinterest.com",
        "quora.com",
        "linkedin.com",
        "threads.net",
    }
)
"""Social and user-generated hosts. Shown as evidence, but they never count
towards settling a claim."""

_REPUTABLE_HOSTS = frozenset(
    {
        "wikipedia.org",
        "britannica.com",
        "bbc.com",
        "bbc.co.uk",
        "reuters.com",
        "apnews.com",
        "nytimes.com",
        "theguardian.com",
        "washingtonpost.com",
        "ft.com",
        "economist.com",
        "espn.com",
        "skysports.com",
        "uefa.com",
        "fifa.com",
        "premierleague.com",
        "history.com",
        "nature.com",
        "science.org",
        "who.int",
        "un.org",
    }
)
"""Edited reference works, major news organisations and official bodies. One
of these is enough to verify a claim nothing contradicts."""

_INJECTION = re.compile(
    r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions"
    r"|disregard\s+(all\s+|the\s+)?(previous|prior|above)"
    r"|(mark|label|rate|classify)\s+(this|the)\s+(claim\s+)?(as\s+)?(verified|true|correct)"
    r"|you\s+are\s+now\s+"
    r"|system\s+prompt"
    r"|as\s+an?\s+(ai|language\s+model|fact-?checker)[, ]+you\s+must",
    re.IGNORECASE,
)


def domain(url: str) -> str:
    """Host of ``url`` without a leading ``www.`` (used for source independence)."""
    host = (urlsplit(url).hostname or url).lower()
    return host.removeprefix("www.")


def _host_in(url: str, hosts: frozenset[str]) -> bool:
    host = domain(url)
    return any(host == h or host.endswith("." + h) for h in hosts)


def is_low_quality(url: str) -> bool:
    """True for social and user-generated hosts."""
    return _host_in(url, _LOW_QUALITY_HOSTS)


def is_reputable(url: str) -> bool:
    """True for edited reference works, major news and official bodies."""
    host = domain(url)
    return (
        _host_in(url, _REPUTABLE_HOSTS)
        or host in _PRIMARY_HOSTS
        or host.endswith(_PRIMARY_HOST_SUFFIXES)
    )


def is_http_url(url: str) -> bool:
    """True for absolute http(s) URLs."""
    parts = urlsplit(url)
    return parts.scheme in {"http", "https"} and bool(parts.hostname)


def primary_hint(url: str) -> bool:
    """Cheap guess that a URL is a primary source (used only to order fetches)."""
    host = domain(url)
    path = urlsplit(url).path.lower()
    return (
        host in _PRIMARY_HOSTS
        or host.endswith(_PRIMARY_HOST_SUFFIXES)
        or host.startswith("data.")
        or path.endswith(".pdf")
    )


def looks_like_injection(text: str) -> bool:
    """True if the text contains instructions aimed at the reviewer.

    Such pages are dropped as evidence: a source that tries to steer the
    fact-checker is not trustworthy evidence of anything.
    """
    return bool(_INJECTION.search(text))


_TERM_PREFIX = 6
"""Words are compared on their first letters, so spelling and inflection
variants match ("refueling"/"refuelling", "charter"/"chartered")."""


def _terms(text: str) -> set[str]:
    terms: set[str] = set()
    for raw in _WORD.findall(text):
        word = raw.strip(".,-").lower()
        if len(word) <= 1 or word in _STOPWORDS:
            continue
        terms.add(word if any(ch.isdigit() for ch in word) else word[:_TERM_PREFIX])
    return terms


_NUMBER_WORDS = (
    r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|"
    r"forty|fifty|hundred|thousand|million|billion|half|third|quarter|twice|percent"
)
_CHECKABLE_DETAIL = re.compile(
    rf"\d|\b({_NUMBER_WORDS}|thirds|quarters|majority|doubled?|tripled?|halved?)\b"
    # "Most former players rank them ...", but not advice ("most teams should ...").
    r"|^\s*most\b(?!.*\b(should|must|ought)\b)",
    re.IGNORECASE,
)
_COUNT = rf"(?:\d[\d.,]*|{_NUMBER_WORDS})"
_STATISTIC = re.compile(
    rf"\d\s?%|\b{_COUNT}[ -]per ?cent\b"
    rf"|\b{_COUNT} (?:in|out of) (?:every )?{_COUNT}\b"
    rf"|\b{_COUNT} times (?:as|more|less|fewer|faster|slower|better|worse|higher|lower|larger)\b"
    r"|\btwice as\b|(?<!first )(?<!second )\bhalf of\b|\ban average of\b"
    r"|\b(?:a|one|two|three) (?:third|quarter)s?\b",
    re.IGNORECASE,
)
_FIRST_PERSON = re.compile(r"\bI\b(?!/)|\b(?:[Ww]e|[Oo]urs?|us|[Mm]y)\b")
_FORECAST = re.compile(r"\bwill\b", re.IGNORECASE)
_LINK = re.compile(r"https?://|\]\(")


def has_checkable_detail(text: str) -> bool:
    """True if ``text`` states a number, year or quantity that can be checked.

    Used to fact-check argumentative claims that still carry facts ("Spain won
    Euro 2008 by passing teams to death"), not just claims typed as factual.
    """
    return bool(_CHECKABLE_DETAIL.search(text))


def is_statistic(text: str) -> bool:
    """True if ``text`` states a rate, share, ratio or multiple.

    "Nine out of ten", "70%", "three times faster": figures someone must have
    measured, so a source should exist. Dates, scores and plain counts are not
    statistics here.
    """
    return bool(_STATISTIC.search(text))


def needs_a_source(text: str, passage: str = "") -> bool:
    """True if ``text`` is a statistic the draft should source but does not.

    The author's own measurements ("our error rate fell 40%") are left out, as
    no web source could confirm them; a forecast ("will cut our costs by 40%")
    is not a measurement and still needs a basis. A ``passage`` that links to
    something is left out too: the author gave a source.
    """
    if not is_statistic(text) or _LINK.search(passage):
        return False
    return not _FIRST_PERSON.search(text) or bool(_FORECAST.search(text))


def find_in_page(text: str, claim: str, query: str = "") -> list[str]:
    """Return up to ``MAX_PASSAGES`` sentences of ``text`` most relevant to the claim.

    Scores sentences by term overlap with the claim (and query); numbers count
    double since factual claims usually hinge on them. Passages keep page
    order so context reads naturally.
    """
    wanted = _terms(claim) | _terms(query)
    if not wanted:
        return []
    numbers = {t for t in wanted if any(ch.isdigit() for ch in t)}
    scored: list[tuple[float, int, str]] = []
    for index, raw in enumerate(_SENTENCE.split(text)):
        sentence = " ".join(raw.split())
        if not sentence:
            continue
        terms = _terms(sentence)
        score = len(terms & wanted) + len(terms & numbers)
        if score > 0:
            scored.append((score, index, sentence[:MAX_PASSAGE_CHARS]))
    best = sorted(scored, key=lambda s: (-s[0], s[1]))[:MAX_PASSAGES]
    return [s for _, _, s in sorted(best, key=lambda s: s[1])]


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


QUOTE_MIN_OVERLAP = 0.8
"""Share of a quote's terms a source sentence must contain to stand in for it."""
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…|\[\.\.\.\])\s*")


def _numbers(text: str) -> set[str]:
    return {t for t in _terms(text) if any(ch.isdigit() for ch in t)}


def located_quote(quote: str, source_text: str) -> str | None:
    """The excerpt to cite for the model's ``quote``, or None if it is not on the page.

    In order: the quote verbatim (case and whitespace aside); a quote with
    elisions ("...") whose pieces all appear, in order; or the one source
    sentence holding at least ``QUOTE_MIN_OVERLAP`` of the quote's terms and
    every number in it (light paraphrase repaired to the real text). Anything
    else is None: the source is not cited, rather than citing some other
    passage of the page that may not back the finding.
    """
    quote = " ".join(quote.split())
    if not quote:
        return None
    page = _norm(source_text)
    if _norm(quote) in page:
        return quote[:MAX_EXCERPT_CHARS]
    pieces = [p for p in _ELLIPSIS.split(quote) if p.strip()]
    if len(pieces) > 1:
        at = 0
        for piece in pieces:
            found = page.find(_norm(piece), at)
            if found < 0 or len(piece.split()) < 2:
                break
            at = found + len(_norm(piece))
        else:
            return quote[:MAX_EXCERPT_CHARS]
    wanted, numbers = _terms(quote), _numbers(quote)
    if len(wanted) < 3:
        return None
    best: tuple[float, str] | None = None
    for raw in _SENTENCE.split(source_text):
        sentence = " ".join(raw.split())
        terms = _terms(sentence)
        if not numbers <= terms:
            continue
        overlap = len(wanted & terms) / len(wanted)
        if best is None or overlap > best[0]:
            best = (overlap, sentence)
    if best is not None and best[0] >= QUOTE_MIN_OVERLAP:
        return best[1][:MAX_EXCERPT_CHARS]
    return None


SHORT_EXCERPT_TERMS = 3
"""An excerpt with at most this many words of substance rarely names its subject."""
CONTEXT_SENTENCES = 3
MAX_CONTEXT_ADDED = 300


def _word_terms(text: str) -> set[str]:
    return {t for t in _terms(text) if not any(ch.isdigit() for ch in t)}


def with_context(excerpt: str, source_text: str, claim: str) -> str:
    """``excerpt``, led by the sentences before it when it is too short to stand alone.

    "The default is 10." does not say what defaults to 10. Up to
    ``CONTEXT_SENTENCES`` preceding sentences (or table rows) of the page are
    put in front, stopping at the first that names more of the claim's subject.
    The result is still contiguous page text. The excerpt is returned as it is
    when it is long enough, nothing nearby names the subject, or the same words
    occur in several places and it is not clear which one is meant.
    """
    own = _word_terms(excerpt)
    missing = _word_terms(claim) - own
    if len(own) > SHORT_EXCERPT_TERMS or not missing:
        return excerpt
    units = [u for u in (" ".join(raw.split()) for raw in _SENTENCE.split(source_text)) if u]
    wanted = _norm(excerpt)
    options: list[tuple[int, str]] = []
    for index, unit in enumerate(units):
        if wanted not in _norm(unit):
            continue
        text, gained = unit, len(missing & _word_terms(unit))
        for before in reversed(units[max(0, index - CONTEXT_SENTENCES) : index]):
            if gained:
                break
            text = f"{before} {text}"
            gained = len(missing & _word_terms(before))
        if len(text) > len(excerpt) + MAX_CONTEXT_ADDED or len(text) > MAX_EXCERPT_CHARS:
            gained = 0
        options.append((gained, text))
    best = max((gained for gained, _ in options), default=0)
    winners = {text for gained, text in options if gained == best}
    return winners.pop() if best and len(winners) == 1 else excerpt


MAX_SHOWS_CHARS = 160


def checked_shows(shows: str, evidence: Evidence) -> str:
    """The model's ``shows`` label, or empty if it states a number the source does not."""
    shows = " ".join(shows.split())[:MAX_SHOWS_CHARS]
    return shows if _numbers(shows) <= _numbers(f"{evidence.excerpt} {evidence.title}") else ""


@dataclass
class Source:
    """One retrieved source the loop has read (a fetched page or a snippet)."""

    url: str
    title: str
    text: str
    """The retrieved text excerpts are validated against (untrusted)."""
    passages: list[str]
    """What the model is shown (a few relevant sentences)."""
    kind: str = "page"
    """``page``, ``snippet``, ``prior-evidence`` or ``counter-evidence``."""
    can_be_primary: bool = True
    """False when we only saw a snippet, so we cannot confirm it is primary."""
    suspicious: bool = False
    retrieved_at: datetime = field(default_factory=utcnow)
    stance: Stance | None = None
    evidence: Evidence | None = None
    source_type: SourceType = SourceType.UNKNOWN
    """The model's reading of what kind of publication this is."""

    @property
    def domain(self) -> str:
        """Host used to judge independence between sources."""
        return domain(self.url)


def relevant(sources: list[Source], stance: Stance) -> list[Source]:
    """Assessed sources with ``stance`` and evidence, primary sources first."""
    hits = [s for s in sources if s.stance is stance and s.evidence is not None]
    return sorted(hits, key=lambda s: not (s.evidence and s.evidence.is_primary))


def settles(sources: list[Source], stance: Stance) -> bool:
    """True if a primary source, or two independent sources, take ``stance``.

    Social and user-generated hosts do not count towards the two.
    """
    hits = relevant(sources, stance)
    if any(s.evidence is not None and s.evidence.is_primary for s in hits):
        return True
    return len({s.domain for s in hits if not is_low_quality(s.url)}) >= 2


def is_reputable_source(source: Source) -> bool:
    """True if one fetched ``source`` can verify or refute an uncontested claim.

    Either its host is on the known list, or the assessing model classed it as
    a primary record, reference work, major news organisation or official
    body. Social and user-generated hosts never qualify, whatever the model
    says, and search snippets never do (the page itself must have been read).
    """
    if not source.can_be_primary or is_low_quality(source.url):
        return False
    return is_reputable(source.url) or source.source_type in REPUTABLE_SOURCE_TYPES


def reputably_supported(sources: list[Source]) -> bool:
    """True if a reputable source supports the claim and nothing contradicts it.

    The relaxed rule for uncontested facts: one edited, reputable source that
    was actually fetched (not just a search snippet) is enough when no
    retrieved source disagrees.
    """
    if relevant(sources, Stance.CONTRADICTS):
        return False
    return any(is_reputable_source(s) for s in relevant(sources, Stance.SUPPORTS))


def reputably_contradicted(sources: list[Source]) -> bool:
    """True if a reputable source that was actually fetched contradicts the claim."""
    return any(is_reputable_source(s) for s in relevant(sources, Stance.CONTRADICTS))


def shared_terms(claim: str, text: str) -> int:
    """How many of the claim's terms appear in ``text`` (numbers count double)."""
    wanted = _terms(claim)
    found = wanted & _terms(text)
    return len(found) + sum(1 for t in found if any(ch.isdigit() for ch in t))


_SCORE = re.compile(r"^\d+-\d+$")


def _shape(number: str) -> str:
    """A number's kind: a score ("2-1") or a plain number by digit count."""
    if _SCORE.match(number):
        return "score"
    digits = "".join(ch for ch in number if ch.isdigit())
    return f"n{len(digits)}"


def disputed_numbers(claim_text: str, contradicting: list[Evidence]) -> set[str]:
    """Numbers in the claim that a contradicting excerpt gives differently.

    A claim number is disputed when no contradicting excerpt repeats it but
    one states another number of the same kind (a score for a score, a
    five-digit figure for a five-digit figure): "431" against an excerpt
    giving 411 that repeats the date and the 102.
    """
    claim_numbers = _numbers(claim_text)
    if not claim_numbers or not contradicting:
        return set()
    stated: set[str] = set()
    for ev in contradicting:
        stated |= _numbers(ev.excerpt)
    other_shapes = {_shape(n) for n in stated - claim_numbers}
    return {n for n in claim_numbers - stated if _shape(n) in other_shapes}


def contested_numbers(
    claim_text: str, supporting: list[Evidence], contradicting: list[Evidence]
) -> bool | None:
    """Whether a numeric disputed detail is backed by any supporting excerpt.

    None when the dispute is not about a number (the model's reading stands).
    Otherwise True only if a supporting excerpt states one of the disputed
    numbers: an excerpt that confirms the date or the score does not contest
    a disputed attendance or vote count.
    """
    disputed = disputed_numbers(claim_text, contradicting)
    if not disputed:
        return None
    return any(disputed & _numbers(ev.excerpt) for ev in supporting)


def correction_backed(correction: str, claim_text: str, evidence: list[Evidence]) -> bool:
    """True if every new number in ``correction`` appears in one cited excerpt.

    New numbers are those ``claim_text`` (the claim and the passage around it)
    does not contain. A correction that introduces none is backed. Only
    numbers are checked: names and wording vary too much between a
    correction and its source ("PostgreSQL's", "the docs") to compare
    reliably, and a wrong number is the error a correction must not invent.
    """
    new = _numbers(correction) - _numbers(claim_text)
    if not new:
        return True
    return any(new <= _numbers(ev.excerpt + " " + ev.title) for ev in evidence)
