# Second Read plugin for Claude Code

Second Read reviews a draft the way a careful editor would, and shows its
sources. Give it an article, a blog post or a design doc and it returns one
report: facts checked against the web with the page that backs each verdict,
the strongest counter-case to your argument, copy edits that keep your voice,
and sentences that closely match text found online.

This plugin bundles the Second Read MCP server and a `/second-read:review-draft`
command. It works in Claude Code only.

## Install

You need [uv](https://docs.astral.sh/uv/) on your PATH and Python 3.12. If you
don't have Python 3.12, run `uv python install 3.12` once. The plugin starts the
server with `uv run` from the lockfile in this folder (`uv.lock`), which pins
the current Second Read release and every package it uses. uv downloads those
packages from PyPI on first use, as wheels only.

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
/second-read:review-draft https://example.com/my-post
/second-read:review-draft design_doc focus: check the latency numbers <paste text>
```

You can also just ask: "Fact-check my draft in drafts/post.md". A review takes
about two minutes.

## What leaves your machine

The server runs on your machine. The project's author runs no server and
receives no data. Your document goes to Anthropic under your key. Search
queries built from its claims, and up to eight exact sentences for the
originality check, go to Tavily (or Anthropic's web search) under your key.
Pages named in search results are fetched directly from your machine. See the
[Privacy section](https://github.com/sbanthia92/second-read#privacy) for the
full list.

## Cost

A review of a 500-700-word draft costs about $0.55 in Anthropic model tokens at
list prices, plus about 30 searches billed on your Tavily plan (or per search
on your Anthropic account without Tavily). Each report's footer shows that
review's model cost.
