# Second Read

<!-- mcp-name: io.github.sbanthia92/second-read -->

[![PyPI version](https://img.shields.io/pypi/v/second-read)](https://pypi.org/project/second-read/)
[![Python version](https://img.shields.io/pypi/pyversions/second-read)](https://pypi.org/project/second-read/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/sbanthia92/second-read/blob/main/LICENSE)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-io.github.sbanthia92%2Fsecond--read-blue)](https://registry.modelcontextprotocol.io/v0/servers?search=io.github.sbanthia92/second-read)
[![Glama MCP server](https://glama.ai/mcp/servers/sbanthia92/second-read/badges/score.svg)](https://glama.ai/mcp/servers/sbanthia92/second-read)

![A demo-mode review running in a terminal (scripted, no keys, no model calls)](https://raw.githubusercontent.com/sbanthia92/second-read/main/docs/demo.gif)

**Website:** <https://shubhambanthia.com/second-read/>

**See a full report:** [sample report](https://github.com/sbanthia92/second-read/blob/main/docs/sample-report.md)
on one of the evaluation's test articles, unedited.

**Try it without keys** (demo mode: placeholder findings, no model calls):

```sh
claude mcp add second-read-demo -e SECONDREAD_FAKE=1 -- uvx second-read
```

Second Read reviews a draft the way a careful editor would, and shows its
sources. You give it an article, a blog post or a design doc, as text, a PDF, a
Word file or a link. It returns one report:

- **Facts checked against the web.** Each claim is looked up, and every
  "this is wrong" comes with the page that says so. CVE IDs and RFC numbers are
  checked against the official NVD and RFC Editor records.
- **The strongest counter-case.** A devil's advocate builds the best argument
  against your piece from sources it retrieves.
- **Copy edits.** Grammar and clarity fixes that keep your voice.
- **Originality notes.** Sentences that closely match text found online, and
  well-known lines used without credit.

It runs as an [MCP](https://modelcontextprotocol.io) server with one tool,
`review_document`, so you can ask for a review from Claude Code or Claude
Desktop. It also has a command-line tool. It runs on your machine with **your
own API keys**; nothing is sent to the author of this project.

A finding looks like this:

> **Factual error** — "Mjällby clinched the title on 20 October 2025 by winning
> 2-0 at IFK Göteborg, with two games to spare"
>
> The date, the 2-0 score and the opponent are confirmed. ESPN and Flashscore
> both say three rounds were left (27 of 30 played), so "two games to spare" is
> wrong.

## What you need

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you).
- An [Anthropic](https://platform.claude.com) API key: `ANTHROPIC_API_KEY`.
- A [Tavily](https://tavily.com) search key: `TAVILY_API_KEY` (recommended).
  Without it, Second Read searches with Anthropic's web search tool on your
  Anthropic key.

### Getting your keys

You need an Anthropic key, and a Tavily key is recommended. Each takes a
couple of minutes: sign up, create a key, copy it.

| Key | Where to get it |
| --- | --- |
| `ANTHROPIC_API_KEY` | Sign in at <https://platform.claude.com>, add credit under Billing, then create a key under **API keys** (<https://platform.claude.com/settings/keys>) |
| `TAVILY_API_KEY` (recommended) | Sign up at <https://app.tavily.com>; the key is shown on the dashboard |

**Without a Tavily key.** Search falls back to Anthropic's web search tool,
billed per search on your Anthropic account plus a small model call each, and
not included in the report's model cost. It is the fallback, not the
recommended setup: it has not been measured in the evaluation, it returns only
short excerpts (fact-check still reads the pages it relies on, but the
originality web check finds less), and searches are slower. An organization
admin can turn web search off in the Claude Console; the review then says so.

The Anthropic key is pay-as-you-go: reviews fail with a clear message if the
account has no credit. Keep keys out of chats and out of version control; put
them in the MCP client's `env` block or in a `.env` file as shown below.

A review of a 500-700-word article takes about two minutes and uses roughly
170,000 tokens on your model key plus about 30 searches. On the evaluation's
smoke set (three ~500-word drafts, December 2026) a review cost about $0.55 in
model tokens at Anthropic's list prices, down from $0.75 before prompt caching
and a Sonnet devil's advocate; search is billed separately on your Tavily plan.
Every report's footer shows that review's model cost.

## Install: Claude Code plugin

The easiest route. You need [uv](https://docs.astral.sh/uv/). In Claude Code:

```text
/plugin marketplace add sbanthia92/second-read
/plugin install second-read@second-read
```

Claude Code asks for your Anthropic key and, optionally, your Tavily key, and
keeps both in your system's secure credential store. Then run
`/second-read:review-draft` with pasted text, a file path (PDF, Word, Markdown
or text) or a public URL, or
just ask Claude to fact-check your draft.

To check the facts in a pull request's description and changed docs (not its
code), run `/second-read:fact-check-pr` with the PR link. See
[`plugin/README.md`](plugin/README.md).

## Install: Claude Code (manual)

```sh
claude mcp add second-read \
  -e ANTHROPIC_API_KEY=your-key \
  -e TAVILY_API_KEY=your-key \
  -- uvx second-read
```

Start Claude Code with a tool timeout longer than a review (a review stops
itself at 10 minutes; the plugin sets the same 15-minute limit for you):

```sh
MCP_TOOL_TIMEOUT=900000 claude
```

Then ask: "Use second-read to review this draft", and paste the text, give the
path of a file (PDF, Word, Markdown or text) or give a public URL.

## Install: Claude Desktop

Add this to `claude_desktop_config.json` (on macOS:
`~/Library/Application Support/Claude/claude_desktop_config.json`), then restart
the app. If Claude Desktop cannot find `uvx`, use its full path (`which uvx`).

```json
{
  "mcpServers": {
    "second-read": {
      "command": "uvx",
      "args": ["second-read"],
      "env": {
        "ANTHROPIC_API_KEY": "your-key",
        "TAVILY_API_KEY": "your-key"
      }
    }
  }
}
```

To try it without keys, replace the `env` block with
`{"SECONDREAD_FAKE": "1"}`. Demo mode returns placeholder findings and makes
no model calls.

## Install: other MCP clients

Any client that runs local (stdio) MCP servers can use the same command. For
Cursor, VS Code and similar, add a server named `second-read` that runs
`uvx second-read` with `ANTHROPIC_API_KEY` and `TAVILY_API_KEY` in its
environment, as in the Claude Desktop example above.

Second Read is listed in the [official MCP Registry](https://registry.modelcontextprotocol.io)
as `io.github.sbanthia92/second-read`, so clients and directories that read the
registry can find it.

ChatGPT and claude.ai on the web connect only to remote (hosted) MCP servers,
so they cannot run Second Read yet. A hosted version is on the
[roadmap](docs/ROADMAP.md).

## Command line

```sh
export ANTHROPIC_API_KEY=your-key TAVILY_API_KEY=your-key
uvx --from second-read secondread review path/to/draft.md --profile opinion > report.md
```

Or keep the keys in a `.env` file and pass it with `--env-file path/to/.env`.

Progress prints to the terminal; the report goes to `report.md`. Use
`--profile design_doc` for technical design docs, or leave the profile out to
let the tool decide. The file can be a PDF or a Word document too, and a URL
works in place of a file path. Add
`--cost-breakdown` to print the model cost by agent, prompt and model after
the review, or `--no-cache` to check everything afresh instead of reusing a
recent review's results. `secondread cache clear` deletes the local review
cache.

## Web page

A page for phones and browsers, where people paste, upload or link a draft and
use their own keys. To try it without keys, from a clone of this repository:

```sh
SECONDREAD_FAKE=1 uv run python -m secondread.web
```

Then open <http://localhost:8080>. Leave out `SECONDREAD_FAKE=1` for real reviews;
the page asks for the keys. To put it online, see [hosting](https://github.com/sbanthia92/second-read/blob/main/docs/HOSTING.md).

## The tool

`review_document` takes:

| Argument | Required | Notes |
| --- | --- | --- |
| `content` | one of these three | The draft as text or markdown (up to 20,000 words) |
| `path` | one of these three | A PDF, Word (`.docx`), Markdown or text file on your computer |
| `url` | one of these three | A public web page to fetch and review |
| `profile` | no | `auto` (default), `opinion` or `design_doc` |
| `focus` | no | A steer, e.g. "check the financial figures" |
| `use_cache` | no | `true` (default) reuses a recent review's results for the parts of the draft that did not change; `false` checks everything afresh |

It returns the report as markdown and sends progress updates while it works.

### PDF and Word files

Files are read on your machine, up to 25 MB and 300 PDF pages.

- **Word:** `.docx` only; save older `.doc` files as `.docx` first. Tracked
  changes are read as if accepted. Comments, headers, footers and footnotes are
  left out.
- **PDF:** running headers, footers and page numbers are dropped, and sentences
  are joined across lines, columns and pages. Scanned PDFs are refused: run text
  recognition (OCR) on them first. Tables come out as loose text, and a word
  hyphenated at a line end is occasionally joined wrongly.
- Pictures and charts are not read in either.

`path` opens only document types (PDF, Word, Markdown, reStructuredText,
AsciiDoc, plain text), so a client cannot be talked into sending, say, a key
file.

The report has these sections: a verdict line; **Must fix** (factual errors and
claims the sources do not back); **Could not verify** (claims it found no
adequate source for, which is not the same as wrong); **Strongest
counter-case**; **Should fix** (structure); **Polish** (copy edits);
**Originality notes**; and an appendix listing every claim with its verdict and
sources.

## Settings

Set these in the MCP client's `env` block, in the environment, or in a `.env`
file (the server reads `.env` from its working directory, or the file named by
`SECONDREAD_ENV_FILE`).

| Variable | Purpose |
| --- | --- |
| `ANTHROPIC_API_KEY` | Anthropic model key |
| `TAVILY_API_KEY` | Web search key (recommended; without it, Anthropic web search is used) |
| `SECONDREAD_SEARCH_PROVIDER` | `tavily` or `anthropic` to choose the search provider when both keys are set |
| `SECONDREAD_SEARCH_PROXY` | An `http://` or `https://` proxy URL for Tavily search only (default off; see below) |
| `SECONDREAD_MODEL_CHEAP`, `_MID`, `_STRONG` | Override the model used for each tier |
| `SECONDREAD_ASSESS_EFFORT` | Thinking effort for judging sources: `low`, `medium` (default) or `high` |
| `SECONDREAD_DEVILS_ADVOCATE_TIER` | Model tier for the devil's advocate: `mid` (default, Sonnet) or `strong` (Opus) |
| `SECONDREAD_CHEAP_PROMPTS` | Prompts to run on the cheap tier (Haiku), comma-separated, or `off`. Default: `factcheck.queries,factcheck.retry,devils_advocate.plan` (they only write search queries) |
| `SECONDREAD_DEEP_BY_LENGTH` | `on` to cap deep research at one claim per 150 words (default `off`) |
| `SECONDREAD_MEMORY_FIRST` | `on` to skip deep research for claims the model is confident are true (default `off`) |
| `SECONDREAD_CITATION_CHECK` | `on` to re-check every cited excerpt with an extra model call (default `off`) |
| `SECONDREAD_EXTRACTION_CACHE` | A directory: re-reviews of identical text reuse the same claims (default off; stores claims on disk) |
| `SECONDREAD_CLAIM_REUSE` | `off` to extract every sentence afresh on a re-review, or a directory for the stored claims (default on, in `~/.cache/secondread/claims`; see below) |
| `SECONDREAD_REVIEW_CACHE` | `off` to check everything afresh on every review, or a directory for the review cache (default on, in `~/.cache/secondread/review`; see below) |
| `SECONDREAD_SEARCH_CACHE_HOURS` | how long search results and fetched pages are reused (default `24`) |
| `SECONDREAD_VERDICT_CACHE_HOURS` | how long verdicts, counter-evidence and copy edits are reused (default `24`) |
| `SECONDREAD_PROMPT_CACHE` | `off` to stop caching the repeated instructions (default `on`) |
| `SECONDREAD_MAX_WORDS` | Document size cap (default 20000) |
| `SECONDREAD_FAKE=1` | Demo mode for the MCP server: no keys, no model calls (the command line has no demo mode) |

### Search behind a proxy

By default search connects directly and ignores `HTTP_PROXY` / `HTTPS_PROXY`.
If your network only allows outbound traffic through a proxy, set
`SECONDREAD_SEARCH_PROXY` to its URL (for example `http://proxy.internal:3128`).
Only the Tavily, Brave and Exa search clients use it; Anthropic web search
does not, and the page fetcher never uses a proxy, because its checks against
private and local addresses depend on connecting itself.

Enable it only with a proxy you trust. A proxy that terminates TLS can read
your search API key and every search query, which is built from your
document's claims.

## Privacy

Second Read runs on your machine. The project's author runs no server and
receives no data.

- **What it collects.** Nothing is collected by the project. To do a review the
  tool handles the document you give it and the web pages it retrieves.
- **What leaves your machine, and where.**
  - Your document goes to Anthropic, under your key and their terms.
  - Search queries built from your document's claims, and up to eight sentences
    quoted exactly for the originality check, go to Tavily (or, without a
    Tavily key, to Anthropic's web search), under your key and their terms.
  - CVE IDs and RFC numbers named in your claims are looked up at NVD and the
    RFC Editor.
  - The plugin's `/second-read:fact-check-pr` reads the pull request from
    GitHub, through your `gh` sign-in if you have one. It posts nothing there.
  - Web pages named in search results are fetched directly from your machine.
    The fetcher refuses private and local network addresses.
- **Storage and retention.** By default the claims extracted from each
  sentence (with the sentence's quoted words) are kept on your machine in
  `~/.cache/secondread/claims` (or `$XDG_CACHE_HOME/secondread/claims`), in a
  folder readable only by you. When you review an edited draft, sentences you
  did not change reuse their claims, and only changed sentences go to the model
  for extraction. A claim that depends on an earlier sentence (say, "it"
  naming a company) is reused only if everything from that sentence to the
  claim is unchanged; edit or rename the subject, or insert a sentence in between,
  and it is extracted again. Set `SECONDREAD_CLAIM_REUSE=off` to store
  nothing, and delete the folder to remove what is kept. If you set
  `SECONDREAD_EXTRACTION_CACHE`, the claims of each whole document are kept in
  that directory too, so a re-review of identical text reuses them. The report
  is returned to your client and is not kept by Second Read. Logs go to your
  terminal and never contain keys or document text.
- **Review cache.** By default search results, fetched page text, fact-check
  verdicts, counter-evidence and copy edits are also kept on your machine, in
  `~/.cache/secondread/review` (or `$XDG_CACHE_HOME/secondread/review`), in
  folders readable only by you. They are never uploaded, and nothing is shared
  between machines. A re-review within 24 hours reuses them, so you pay again
  only for what you changed:
  - A **verified or wrong** claim keeps its verdict until you edit its
    sentence, or the text that says what it is about. If "Messi is a left
    footer" becomes "Ronaldo is a left footer", a later "He won 5 Ballon d'Ors"
    is checked again, even in another paragraph.
  - An **unsupported or could-not-verify** claim is checked again on every
    review, even if you changed nothing. A search or page already seen in the
    last 24 hours is not requested again.
  - The **counter-case** keeps the evidence found for each unchanged claim and
    is rewritten from it.
  - **Copy edits** are kept for every paragraph, heading and list item you did
    not touch.

  Structure, the plan and the report's conflict rules look at the whole draft,
  so they always run again. Changing the model or the profile checks facts
  afresh. Set `SECONDREAD_REVIEW_CACHE=off` to store nothing, and change how
  long entries last with `SECONDREAD_SEARCH_CACHE_HOURS` and
  `SECONDREAD_VERDICT_CACHE_HOURS`. When anything was reused, the report ends
  with one short line saying what came from the cache and how many claims were
  checked again (the JSON report has the same counts under `cache`). To check
  everything afresh for one review, pass `--no-cache` to `secondread review`,
  or `use_cache: false` to the MCP tool. `secondread cache clear` deletes
  everything kept.
- **Sharing.** Nothing is shared with anyone else. The only third parties are
  the model and search providers above, which you choose by supplying their keys.
- **Keys.** Read from your environment or a `.env` file you control, and never
  logged.
- **Contact.** Questions or concerns: open an issue at
  <https://github.com/sbanthia92/second-read/issues>. For security problems see
  [`SECURITY.md`](docs/SECURITY.md).

## How well it works

**What was tested.** The ten hard documents of the evaluation set (31-40):
articles and design docs written for the test, with errors planted that cannot
be settled from memory (recent results, exact figures, vote counts). Each has
an answer key recording the sentence and the true value: 45 planted wrong
facts, 10 unsupported claims, 10 weak arguments, and 43 marked true facts used
to count false alarms. Each document was reviewed once (December 2026) by two
setups:

- **Single prompt:** one request to Claude Opus 5.5, "review this and argue the
  other side". No web search, so it cannot look anything up or cite a page.
- **Second Read:** the full review described below, with web search.

**What "caught" means.** The report has a factual-error finding on the
sentence that holds the planted error. A "could not verify" note does not
count, so a careful miss scores as a miss. A false alarm is a factual-error or
unsupported finding on one of the 43 marked true facts.

| | Single prompt | Second Read |
| --- | --- | --- |
| Planted wrong facts caught (of 45) | 18 (40%) | 39 (87%) |
| ...with a cited source | 4% | 87% |
| ...flagged at any level | 56% | 96% |
| True facts called wrong (of 43) | 7 (16%) | 1 (2%) |
| True facts confirmed with a source | 0% | 70% |
| Weak arguments rebutted (of 10) | 5 | 9 |
| Unsupported claims caught (of 10) | 9 | 7 |
| Grammar errors caught | 93% | 97% |
| Borrowed sentences caught | 100% | 86% |
| Model cost per document | $0.07 | $0.54, plus about 32 searches |
| Time per document | 27 s | 122 s |

95% intervals: wrong facts caught 27-55% for the single prompt and 74-94% for
Second Read, which do not overlap; false alarms 8-30% and 0-12%, which overlap
slightly. The grammar and borrowed-sentence rows are from a later run of
release 0.1.7, which moved copy edit to Opus and added the famous-line check.

**Reading the result.** Second Read earns its cost on claims that need looking
up: it caught about twice as many planted wrong facts, called far fewer true
facts wrong, and every finding names its source so you can check it in one
click. It also catches more grammar errors than the single prompt and is
close on borrowed sentences (6 of 7 against 7 of 7). The single prompt is
about ten times cheaper and four times faster.

**Limits of this test.** One run of ten documents, so each wrong fact is worth
about two points and run-to-run variation is not included (two runs agree on
about 90% of the verdicts they share). The documents were written for the test.
These numbers were measured before the latest fact-check changes (settling a
disputed number on one reputable source, checking headings and venues,
holding back on changing figures), which have not been re-measured. Saved
reports can be rescored for free (`eval/README.md`).

Getting the most from it:

- Open the cited source before acting on a "factual error". The report links
  the page and quotes the passage it relied on.
- Search results change, so two runs on the same draft can differ slightly.
- The originality check is a heuristic: it flags close matches found online
  and lines a model recognises as famous, which it can misattribute.
- Sources are web pages; PDFs found online are not read as evidence (a draft
  can be a PDF).

## How it works

An orchestrator runs specialist agents and settles their disagreements:

1. A **claim extractor** splits the document into its thesis, supporting
   claims and checkable facts.
2. In parallel: a **fact-checker** researches each fact in a bounded loop
   (search, fetch, read, assess; at most three rounds per claim), checking CVE
   IDs and RFC numbers against NVD and the RFC Editor first; a **devil's
   advocate** gathers counter-evidence; a **copy editor**; an **originality
   checker** (web search for articles, plus a model check for famous lines);
   and, for design docs, a **structure reviewer**.
3. A reaction round: a verified fact the devil's advocate disputes is
   re-checked, and the two argue once over the most important disagreements.
4. Fixed rules settle what is left (for example, a grammar fix on a sentence
   flagged as wrong is kept with a note to fix the fact first), findings are
   ranked, and the report is written.

[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) describes how the system is
built, [`docs/design.md`](docs/design.md) the decisions behind it and their
trade-offs, and [`docs/contracts.md`](docs/contracts.md) the shared types.

## Development

```sh
uv sync
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

Tests run offline with fakes. Tests that call real providers are marked `live`
and skipped by default (`uv run pytest -m live`). The evaluation harness and
its 40 seeded documents are in `eval/` (see `eval/README.md`); running it
against real providers spends money on your keys.

### Integration tests

`tests/integration` runs real reviews of one- and two-line fixtures with real
keys, to catch what offline tests cannot: a review that no longer runs end to
end. Each test checks one thing and asserts on structure (verdict, source,
section), never on wording. They are skipped by default and skip themselves
when a key they need is missing.

```sh
# keys from the environment or ./.env
uv run pytest -m integration tests/integration -rs
# one test
uv run pytest -m integration "tests/integration/test_review.py::test_01_true_claim_is_verified_with_a_source"
```

A run spends money: 13 short reviews (tests that look at the same review
share one run). The first full run in CI cost about $0.37 in model calls plus
28 Tavily searches and took 3 minutes. The suite runs the strong tier on
`claude-sonnet-5-5` instead of Opus unless `SECONDREAD_MODEL_STRONG` is set.
At the end it prints the model cost and search count per review; set
`SECONDREAD_IT_COST_FILE=path.json` to save them. Do not run it with
`--showlocals` (`-l`): pytest would print local variables, keys included.

In CI the `integration` job in `ci.yml` runs after the offline checks pass,
on pull requests from branches in this repository that change code, using the
`ANTHROPIC_API_KEY` and `TAVILY_API_KEY` repository secrets. A newer push
cancels the older run. `integration-canary.yml` runs test 1 nightly and opens
an issue (or comments on the open one) when it fails.

### Acceptance test

`tests/acceptance` checks a release the way a user gets it. It reviews a short
article with four planted wrong facts, a grammar error and two true facts
(`channel-tunnel.md`, with its answer key in the evaluation's format) through
three install paths: `uvx --from second-read==X secondread review`, the
`uvx second-read==X` MCP server, and the plugin's own server entry in
`plugin/.mcp.json`. Each must flag every planted wrong fact as a factual error,
suggest the grammar fix, and call no true fact wrong. It uses the product's
default models and installs from PyPI, so it runs after a release is
published: `acceptance.yml` starts when the publish workflow succeeds and opens
an issue if it fails.

```sh
uv run pytest -m acceptance tests/acceptance -rs
# another version, or a local wheel
SECONDREAD_ACCEPTANCE_SPEC=second-read==0.1.16 uv run pytest -m acceptance tests/acceptance -rs
```

A run is three reviews, about $1 in model calls plus about 40 Tavily
searches. The checks of its scoring run offline with the other tests.

## Status

The local MCP server and command-line tool work. A hosted version (sign in,
add a key once, get the report by email) is designed in the
[roadmap](docs/ROADMAP.md#planned-hosted-service) but not built.
[`docs/ROADMAP.md`](docs/ROADMAP.md) lists what comes next.

## License

MIT. See `LICENSE`.
