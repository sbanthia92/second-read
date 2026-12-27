# Second Read plugin for Claude Code

Second Read reviews a draft the way a careful editor would, and shows its
sources. Give it an article, a blog post or a design doc and it returns one
report: facts checked against the web with the page that backs each verdict,
the strongest counter-case to your argument, copy edits that keep your voice,
and sentences that closely match text found online.

This plugin bundles the Second Read MCP server and two commands:

- `/second-read:review-draft` reviews a draft.
- `/second-read:fact-check-pr` checks the facts in a pull request's description
  and changed docs, not the code.

It works in Claude Code only.

## Install

You need [uv](https://docs.astral.sh/uv/) on your PATH: the plugin starts the
server with `uvx`, pinned to the current Second Read release, which it downloads
from PyPI on first use.

In Claude Code:

```text
/plugin marketplace add sbanthia92/second-read
/plugin install second-read@second-read
```

## Keys

On install, Claude Code asks for two keys:

- **Anthropic API key** (required). Create one at
  <https://platform.claude.com/settings/keys> after adding credit under Billing.
- **Tavily API key** (optional, recommended). Get one at
  <https://app.tavily.com>. Leave it empty and search uses Anthropic's web
  search tool on your Anthropic key.

Both are marked sensitive: Claude Code masks them as you type and keeps them in
your system's secure credential store, not in `settings.json`. They are passed
only to the local Second Read server as environment variables. To change them
later, run `/plugin`, pick Second Read and open its configuration.

## Use

```text
/second-read:review-draft drafts/post.md
/second-read:review-draft ~/Documents/report.pdf
/second-read:review-draft https://example.com/my-post
/second-read:review-draft design_doc focus: check the latency numbers <paste text>
```

A file can be a PDF, a Word document (`.docx`), Markdown or plain text. Scanned
PDFs are not read.

You can also just ask: "Fact-check my draft in drafts/post.md". A review takes
about two minutes.

### Fact-check a pull request

```text
/second-read:fact-check-pr https://github.com/owner/repo/pull/123
/second-read:fact-check-pr owner/repo#123 focus: check the version numbers
```

It checks the title, the description, and the paragraphs, list items and table
rows the pull request changes in documentation files (Markdown, MDX,
reStructuredText, AsciiDoc and plain text). It skips code, including code blocks
in docs. You get a short result: each wrong fact with the correct one and its
source, one line for each claim it could not confirm, and the cost. Ask for the
full report to see every claim. It is not a code review, and it posts nothing on
the pull request.

- **Good at:** versions, dates, figures, and what named products and standards
  do. CVE IDs and RFC numbers are checked against the official NVD and RFC
  Editor records.
- **Cannot check:** claims about the project itself ("this makes startup
  faster"), because the web cannot confirm them. It leaves them out and says how
  many. If a pull request states nothing else, it asks before spending money.
- **Private repositories** need the [GitHub CLI](https://cli.github.com),
  signed in with `gh auth login`. Public ones work without it.
- **Large pull requests:** one check covers about 4,000 words. Above that, it
  asks which files to check.

## What leaves your machine

The server runs on your machine. The project's author runs no server and
receives no data. Your document goes to Anthropic under your key. Search
queries built from its claims, and up to eight exact sentences for the
originality check, go to Tavily (or Anthropic's web search) under your key.
CVE IDs and RFC numbers named in its claims are looked up at NVD and the RFC
Editor. Pages named in search results are fetched directly from your machine.
`/second-read:fact-check-pr` reads the pull request from GitHub and then sends
its text the same way as any document, private repositories included.
See the [Privacy section](https://github.com/sbanthia92/second-read#privacy)
for the full list.

## Cost

A review of a 500-700-word draft costs about $0.55 in Anthropic model tokens at
list prices, plus about 30 searches billed on your Tavily plan (or per search
on your Anthropic account without Tavily). Each report's footer shows that
review's model cost. A pull request check runs the same review, so it costs
about the same for the same amount of text.
