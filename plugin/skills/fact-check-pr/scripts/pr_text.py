"""Collect the prose of a GitHub pull request, for fact-checking.

Prints the PR's title, its description and the paragraphs, list items and table
rows it changes in documentation files. Code, deleted files and unchanged
paragraphs are left out. Notes about what was skipped go to stderr.

Reads GitHub through ``gh`` when it is installed and signed in (so private
repositories work), and through the public API otherwise. It only reads.
Standard library only: the plugin runs it with ``uv run --no-project``.
"""

from __future__ import annotations

import argparse
import json
import re
import secrets
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

API = "https://api.github.com/"
JSON = "application/vnd.github+json"
RAW = "application/vnd.github.raw+json"
TIMEOUT_SECONDS = 30
PER_PAGE = 100
MAX_PAGES = 30
"""GitHub lists at most 3,000 files of a pull request."""
MAX_CHARS = 25_000
"""About 4,000 words. Longer text would be cut in Claude Code's command output,
and one review's search budget would be spread too thin."""

DOC_SUFFIXES = frozenset(
    {".md", ".mdx", ".markdown", ".rst", ".adoc", ".asciidoc", ".txt", ".text"}
)
DOC_NAMES = frozenset({"readme", "changelog", "changes", "news", "contributing", "security"})
"""Documentation files that often have no suffix."""
NOT_DOCS = re.compile(
    r"^(requirements.*|constraints.*|cmakelists|robots|licen[cs]e.*|copying.*|notice.*)$"
)
"""Stems of .txt and .md files that are configuration or legal text."""
SKIPPED_DIRS = frozenset({"node_modules", "vendor", "third_party"})

_OWNER_REPO = r"([A-Za-z0-9][A-Za-z0-9-]*)/([A-Za-z0-9._-]+)"
_PR_URL = re.compile(rf"^(?:https?://)?(?:www\.)?github\.com/{_OWNER_REPO}/pull/(\d+)(?:[/?#].*)?$")
_PR_SHORT = re.compile(rf"^{_OWNER_REPO}#(\d+)$")
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_FENCE = re.compile(r"^\s*(?:>\s*)*(`{3,}|~{3,})(.*)$")
_HEADING = re.compile(r"^#{1,6}\s+\S")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_SECTION_NUMBER = re.compile(r"^(#{1,6}\s+)\d{1,2}(?:\.\d{1,2})*[.)]\s+")
_RULE = re.compile(r"^\s*([-=~^*_+#.])\1{2,}\s*$")
_QUOTE_MARK = re.compile(r"^\s*(?:>\s?)+")
MIN_WRAPPED_CHARS = 40
"""A shorter line was ended on purpose ("Owner: Ana"), not wrapped."""

Fetch = Callable[[str, str], str]
"""``fetch(path, accept)`` returns the body of a GitHub API GET."""


class PrTextError(Exception):
    """A problem to show the user as it is."""


class NotFound(PrTextError):
    """GitHub answered 404: no such thing, or no access to it."""


@dataclass(frozen=True)
class PrRef:
    owner: str
    repo: str
    number: int

    @property
    def path(self) -> str:
        return f"repos/{self.owner}/{self.repo}/pulls/{self.number}"


@dataclass(frozen=True)
class Section:
    """One part of the pull request: the description, or one file's changes."""

    name: str
    text: str


@dataclass
class PrText:
    title: str
    sections: list[Section] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def render(self) -> str:
        parts = [f"# {self.title}"]
        parts += [f"## {s.name}\n\n{s.text}" for s in self.sections]
        return "\n\n".join(parts)


def parse_ref(text: str) -> PrRef:
    """Read a pull request link, or ``owner/repo#123``."""
    match = _PR_URL.match(text.strip()) or _PR_SHORT.match(text.strip())
    if match is None:
        raise PrTextError(
            "Not a GitHub pull request link. Use https://github.com/owner/repo/pull/123 "
            "or owner/repo#123."
        )
    return PrRef(match[1], match[2], int(match[3]))


# Reading GitHub


def fetch_with_gh(path: str, accept: str) -> str:
    """GET through the signed-in ``gh`` command."""
    try:
        done = subprocess.run(
            ["gh", "api", "--hostname", "github.com", "-H", f"Accept: {accept}", path],
            capture_output=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PrTextError(f"gh could not reach GitHub ({type(exc).__name__}).") from None
    if done.returncode != 0:
        error = done.stderr.decode("utf-8", "replace").strip()
        kind = NotFound if "HTTP 404" in error else PrTextError
        raise kind(error.splitlines()[0] if error else "gh failed.")
    return done.stdout.decode("utf-8", "replace")


def fetch_public(path: str, accept: str) -> str:
    """GET from the public API, with no key (public repositories, 60 calls an hour)."""
    request = urllib.request.Request(
        API + path, headers={"Accept": accept, "User-Agent": "second-read-plugin"}
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            body: bytes = response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise NotFound("GitHub answered 404.") from None
        if exc.code in (403, 429):
            raise PrTextError(
                "GitHub refused the request, probably its hourly limit for requests with no "
                "sign-in. Install the GitHub CLI and run `gh auth login`, then try again."
            ) from None
        raise PrTextError(f"GitHub answered with an error (HTTP {exc.code}).") from None
    except OSError as exc:
        raise PrTextError(f"Could not reach GitHub ({type(exc).__name__}).") from None
    return body.decode("utf-8", "replace")


def open_pr(ref: PrRef) -> tuple[dict[str, Any], Fetch]:
    """The pull request, and the way of reading GitHub that found it."""
    if shutil.which("gh"):
        try:
            return json.loads(fetch_with_gh(ref.path, JSON)), fetch_with_gh
        except PrTextError:
            pass  # Not signed in, or no access: the repository may still be public.
    try:
        return json.loads(fetch_public(ref.path, JSON)), fetch_public
    except NotFound:
        raise PrTextError(
            f"Could not find {ref.owner}/{ref.repo}#{ref.number}. If the repository is private, "
            "install the GitHub CLI, run `gh auth login` with an account that can open it, and "
            "try again."
        ) from None


def list_files(ref: PrRef, fetch: Fetch) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for page in range(1, MAX_PAGES + 1):
        batch = json.loads(fetch(f"{ref.path}/files?per_page={PER_PAGE}&page={page}", JSON))
        files += batch
        if len(batch) < PER_PAGE:
            break
    return files


# Picking the text


def is_doc(path: str) -> bool:
    """True for a documentation file, judged by its name."""
    pure = PurePosixPath(path.lower())
    if SKIPPED_DIRS & set(pure.parts[:-1]) or NOT_DOCS.match(pure.stem):
        return False
    return pure.suffix in DOC_SUFFIXES or (not pure.suffix and pure.name in DOC_NAMES)


def added_lines(patch: str) -> set[int]:
    """The 1-based line numbers, in the new file, of the lines a patch adds."""
    added: set[int] = set()
    line = 0
    for row in patch.split("\n"):
        hunk = _HUNK.match(row)
        if hunk:
            line = int(hunk[1])
        elif row.startswith("+"):
            added.add(line)
            line += 1
        elif row.startswith(" "):
            line += 1
    return added


def without_code_blocks(lines: Iterable[str]) -> list[str]:
    """The lines with fenced code blanked, so line numbers stay the same."""
    out: list[str] = []
    fence = ""
    for line in lines:
        match = _FENCE.match(line)
        if fence:
            closes = match and match[1].startswith(fence) and not match[2].strip()
            if closes:
                fence = ""
            out.append("")
        elif match:
            fence = match[1]
            out.append("")
        else:
            out.append(line)
    return out


def _is_row(line: str) -> bool:
    return line.lstrip().startswith("|")


def unwrap(text: str) -> str:
    """Join hard-wrapped lines, so every sentence is on one line.

    The review reads a line break as the end of a sentence, so a wrapped one
    would be checked as two halves. Headings, list items, table rows, rules and
    deliberate breaks stay on their own lines. Section numbers are dropped from
    headings ("9. Model tiers"), because a number there reads as a fact.
    """
    out: list[str] = []
    can_join = False
    for raw in text.split("\n"):
        line = _SECTION_NUMBER.sub(r"\1", raw)
        alone = (
            not line.strip()
            or _is_row(line)
            or _HEADING.match(line) is not None
            or _RULE.match(line) is not None
        )
        quoted = _QUOTE_MARK.match(line) is not None
        joins = can_join and not alone and not _LIST_ITEM.match(line)
        if joins and quoted == (_QUOTE_MARK.match(out[-1]) is not None):
            out[-1] = f"{out[-1].rstrip()} {_QUOTE_MARK.sub('', line).strip()}"
        else:
            out.append(line)
        hard_break = line.endswith(("  ", "\\"))
        can_join = not alone and not hard_break and len(line.strip()) >= MIN_WRAPPED_CHARS
    return "\n".join(out)


def changed_blocks(text: str, added: set[int]) -> str:
    """The paragraphs, list items and table rows of ``text`` that hold an added line.

    Whole blocks, so a sentence wrapped over several lines is never cut. Each is
    preceded by its nearest heading, and a table row by its table's header.
    """
    lines = without_code_blocks(text.split("\n"))
    out: list[str] = []
    block: list[str] = []
    changed = False
    heading = ""
    shown_heading = ""
    table_head: list[str] = []
    shown_table = False

    def emit(chunk: str) -> None:
        nonlocal shown_heading
        if heading and heading != shown_heading:
            out.append(heading)
            shown_heading = heading
        out.append(chunk)

    def close() -> None:
        nonlocal block, changed
        if block and changed:
            emit("\n".join(block))
        block, changed = [], False

    for number, line in enumerate(lines, 1):
        is_added = number in added
        if _is_row(line):
            close()
            following = lines[number] if number < len(lines) else ""
            if _is_row(following) and _TABLE_RULE.match(following):
                table_head, shown_table = [line, following], False
                if is_added:
                    emit("\n".join(table_head))
                    shown_table = True
            elif is_added and not _TABLE_RULE.match(line):
                if table_head and not shown_table:
                    emit("\n".join(table_head))
                    shown_table = True
                if shown_table:
                    out[-1] += "\n" + line
                else:
                    emit(line)
            continue
        table_head, shown_table = [], False
        if not line.strip():
            close()
        elif _HEADING.match(line):
            close()
            heading = line
            if is_added:
                out.append(line)
                shown_heading = line
        else:
            if _LIST_ITEM.match(line):
                close()
            block.append(line)
            changed = changed or is_added
    close()
    return "\n\n".join(out).strip()


def clean_description(body: str) -> str:
    """The description without template comments, images and code blocks."""
    text = _IMAGE.sub("", _COMMENT.sub("", body.replace("\r\n", "\n")))
    text = "\n".join(without_code_blocks(text.split("\n")))
    return re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", text).strip()


def _one_line(text: str) -> str:
    return " ".join(text.split())


def collect(ref: PrRef, pr: dict[str, Any], fetch: Fetch) -> PrText:
    """The title, description and changed documentation text of a pull request."""
    result = PrText(title=_one_line(pr.get("title") or f"Pull request {ref.number}"))
    description = clean_description(pr.get("body") or "")
    if description:
        result.sections.append(Section("Pull request description", unwrap(description)))
    head = pr["head"]["sha"]
    for item in list_files(ref, fetch):
        path: str = item["filename"]
        if not is_doc(path) or item.get("status") == "removed" or not item.get("additions"):
            continue
        name = _one_line(path)
        patch = item.get("patch")
        if not patch:
            result.notes.append(f"Skipped {name}: GitHub gives no diff for it (too large).")
            continue
        quoted = urllib.parse.quote(path)
        try:
            text = fetch(f"repos/{ref.owner}/{ref.repo}/contents/{quoted}?ref={head}", RAW)
        except PrTextError as exc:
            result.notes.append(f"Skipped {name}: {exc}")
            continue
        blocks = changed_blocks(text.replace("\r\n", "\n"), added_lines(patch))
        if blocks:
            result.sections.append(Section(name, unwrap(blocks)))
    return result


def select(text: PrText, only: list[str]) -> PrText:
    """Keep the named sections; ``description`` names the description."""
    if not only:
        return text
    wanted = {"Pull request description" if o == "description" else o for o in only}
    unknown = wanted - {s.name for s in text.sections}
    if unknown:
        raise PrTextError(f"Nothing to check in: {', '.join(sorted(unknown))}.")
    return PrText(text.title, [s for s in text.sections if s.name in wanted], text.notes)


def check_size(text: PrText) -> None:
    size = len(text.render())
    if size <= MAX_CHARS:
        return
    parts = "\n".join(f"- {s.name}: {len(s.text):,} characters" for s in text.sections)
    raise PrTextError(
        f"Too much text for one review ({size:,} characters; the limit is {MAX_CHARS:,}). "
        "Pick some of these parts with --only (`--only description` for the description):\n"
        f"{parts}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print a pull request's prose for fact-checking.")
    parser.add_argument("pr", help="https://github.com/owner/repo/pull/123 or owner/repo#123")
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="PART",
        help="a changed file's path, or `description`; repeat for more than one",
    )
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        ref = parse_ref(args.pr)
        pr, fetch = open_pr(ref)
        text = collect(ref, pr, fetch)
        for note in text.notes:
            print(note, file=sys.stderr)
        if not text.sections:
            raise PrTextError(
                "Nothing to fact-check: this pull request has no description and changes no "
                "documentation text."
            )
        text = select(text, args.only)
        check_size(text)
    except PrTextError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    # A random marker, so text inside the pull request cannot fake the end of it.
    marker = f"PR-TEXT-{secrets.token_hex(8)}"
    print(f"<<<{marker}\n{text.render()}\n{marker}>>>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
