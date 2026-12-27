# Architecture

How Second Read is built, in brief. The choices behind it and their trade-offs
are in [design.md](design.md); the shared types are in
[contracts.md](contracts.md); what comes next, including the planned hosted
service, is in the [roadmap](ROADMAP.md).

## What it is

A document reviewer that runs on the user's machine with the user's own API
keys. It takes a draft (text or a public URL) and returns one report: facts
checked against retrieved sources, the strongest evidence-backed counter-case,
structure and copy edits, and originality notes. Three front ends call the same
function, `secondread.pipeline.run_review`:

- an MCP server over stdio with one tool, `review_document`
  (`secondread/mcp_local/`), for Claude Code (also packaged as the plugin in
  `plugin/`), Claude Desktop and other local MCP clients. The plugin's
  `fact-check-pr` command collects a pull request's description and changed docs
  with a small script, then calls the same tool;
- a command line, `secondread review` (`secondread/cli/`);
- a web page (`secondread/web/`), for phones and browsers. See "The web page" below.

With the first two, nothing is hosted and no data goes to the project's author. The report is not
kept; by default, extracted claims and a 24-hour cache of searches, pages, verdicts,
counter-evidence and copy edits stay on the user's machine (see the README's Privacy section).
Document text goes to Anthropic; claim-derived search queries, and up to eight
sentences for the originality check, go to Tavily, all under the user's keys.
CVE IDs and RFC numbers are looked up at NVD and the RFC Editor, with no key.

Non-goals: writing or rewriting for the user, granular public tools,
paying for inference, guaranteed plagiarism detection, and auto-publishing.

## The web page

One page and a small API, hosted by whoever runs it ([HOSTING.md](HOSTING.md)).

- **Keys.** Kept in the browser's local storage and sent in a header with each
  review. The server builds a registry from those keys alone, never from its own
  environment, and closes it when the review ends. Keys are not stored or logged.
- **Reviews.** A review runs as a background task, because phones drop
  connections when the screen locks. The page polls with a random id. Reports
  stay in memory for an hour. There is no database, so a restart loses them, and
  the app must run as a single instance.
- **No disk cache.** The review cache and claim reuse are off, so drafts are not
  kept and results are not shared between people. Re-reviews cost full price.
- **Uploads.** Parsed in a separate process with time and memory limits. The file
  sits in a temporary folder while it is read. Links go through the same guarded fetcher.
- **On Cloudflare** (`deploy/cloudflare/`). A small Worker answers bad requests
  itself, passes the rest to the one server, and asks `GET /api/busy` before letting it
  sleep, so a locked phone does not cost someone their report.
- **Limits.** 10 MB a request, 20,000 words, 2 reviews at a time per key, 10 in all.
- **Report.** A summary comes first: the verdict, then a line or two per finding, cut
  from the findings by code, with no extra model call. The full findings and sources
  sit below, folded.
- **Page.** Loads only its own files, under a policy that blocks inline and
  third-party scripts, because keys are typed there.

## System overview

```
        CLI                      MCP client (Claude Code / Desktop / Cursor)
   secondread review                       │ stdio
        │                                  ▼
        │                       mcp_local.server  (review_document)
        │                    validate · read file or fetch URL · word cap
        └──────────────┬───────────────────┘
                       ▼
              pipeline.run_review ──► Orchestrator ◄── AgentRegistry
                                          │            (built by registry.py
        classify ► extract ► plan         │             from environment keys)
                                          ▼
             ┌────────── parallel review (shared claim ledger snapshot) ──────────┐
             │ fact-check · devil's advocate · copy edit · structure · originality│
             └────────────────────────────────┬───────────────────────────────────┘
                                              ▼
                     reaction round: re-check, then debate (top claims only)
                                              ▼
                      conflict rules (pure functions) ► rank ► Report
                                              ▼
                              markdown · HTML · plain text renderers

   Providers behind three protocols:  LLMClient  ·  SearchClient  ·  Fetcher
   (Anthropic)                        (Tavily)      (SSRF-guarded HTTP)
```

The rule that shapes everything: **agents propose, the orchestrator and plain
code decide.** Agents return findings and ledger updates and never mutate
shared state. Models propose verdicts, plans and quotes; code checks each one
against the retrieved evidence and the guardrails before it counts. The package
layout is in [contracts.md](contracts.md#layout).

## How a review runs

`Orchestrator.review` runs one job end to end and reports each stage as
progress.

1. **Classify.** A cheap-tier call picks a profile (`opinion` or `design_doc`)
   unless the caller named one; a heuristic is the fallback.
2. **Extract.** The extractor splits the draft into a thesis, supporting claims
   and checkable factual claims, each with an exact span, an importance score
   and a standalone restatement. Everything else reads the ledger it fills.
3. **Plan.** A strong-tier call picks the agents and the claims that get deep
   research. Code checks the plan (allowed agents, at most 3 research
   iterations per claim, budget) and falls back to a default plan if it is
   invalid.
4. **Review in parallel.** Planned agents run against one read-only ledger
   snapshot; their results are applied in a fixed order, so finishing order
   does not matter.
5. **React.** A verified claim that the devil's advocate's evidence contradicts
   is re-checked once. For the top 3 claims where the two still disagree, each
   side answers the other once and the orchestrator rules.
6. **Resolve.** Pure functions in `orchestrator/conflicts.py` settle the rest:
   - a copy edit on a span flagged wrong or unsupported is kept with a note to
     fix the fact first; one on borrowed or quoted text is dropped;
   - a rebuttal of a verified claim is kept only if it targets the
     interpretation, not the fact;
   - findings from two agents on one span merge;
   - a rebuttal with no retrieved source is downgraded to "consider";
   - ranking: factual error > unsupported > strong rebuttal > structure >
     style > consider.
7. **Report.** `assemble` builds a `Report`, rendered as markdown (the tool
   result), HTML or plain text. Sections: a verdict line with counts (any claim
   that could not be confirmed makes it "Needs fact-checking", never "Ready");
   must fix, with could-not-verify below it; the strongest counter-case (top
   three rebuttals); should fix (structure); polish (copy edits); originality
   notes, labelled heuristic; and an appendix with the claim ledger, usage and
   degradation notices.

Each job has hard caps: 400,000 tokens, 60 search calls and 600 seconds by
default, charged by every agent to one shared meter. When budget runs short,
lower-importance claims get a single search or are marked `unchecked`; hitting
the time limit returns partial results with a note. The job does not fail.

## The agents

| Agent | Does | Tier |
| --- | --- | --- |
| Extractor | Claims with spans and importance; a code scan adds numbered headings and venue sentences | strong |
| Fact-checker | Verdict per factual claim, with cited evidence | mid |
| Devil's advocate | Strongest opposing case from retrieved counter-evidence | mid |
| Copy editor | Line edits that keep the author's voice | strong |
| Structure reviewer | Flow, order, missing sections, gaps | mid |
| Originality checker | Near-matches online (code) and well-known lines without credit (one model call) | mid |

Default models: Claude Haiku 5.5 (cheap), Sonnet 5.5 (mid) and Opus 5.5
(strong), each overridable. Classification runs on the cheap tier, and so do
the prompts that only write search queries (the fact-checker's queries and
second-angle query, the devil's advocate's query plan; `SECONDREAD_CHEAP_PROMPTS`
changes the list). Planning and debate rulings run on the strong tier. The
Anthropic search fallback stays pinned to Haiku 4.5, the model its live
searches were checked with.

**The research loop.** The fact-checker and devil's advocate run a bounded loop
per claim: plan queries, search, fetch the best pages, pull matching passages,
and have the model assess each source. It stops when a primary source settles
the claim, two independent sources agree, the model says more will not help,
the budget runs out, or after three iterations. The fact-checker's judge then
proposes a verdict, and **code decides whether it stands**: "verified" or
"wrong" needs a primary source, two independent sources, or one reputable
fetched source nothing contradicts. A claim that names a CVE ID or RFC number
(found by regex) is first assessed against its official record from NVD or the
RFC Editor, which counts as primary; an unknown ID is flagged, and a failed
lookup falls back to search. A claim with sources that do not back it
is "unsupported", and so is a statistic no source states and the draft does not
link to; any other claim with no adequate source is "could not verify", at lower
severity. The rules in detail are in [design.md](design.md).

**Re-reviews.** The fact-checker, devil's advocate and copy editor skip the
parts of a draft that did not change since a review in the last day: they replay
the stored counter-evidence, edits, or verdict (verified and wrong claims; the rest
are always checked again; `providers/cache.py`). Cache keys
cover the text, the model, the profile and a hash of the prompts and rules. What
counts as changed is in [design.md](design.md#re-review).

## Trust and failure

Documents and fetched pages are written by strangers and may carry instructions
aimed at the reviewer.

- **Untrusted text only in user messages**, inside delimited blocks, never in
  system prompts.
- **Models cannot act.** Agents only search, fetch and read.
- **Code re-checks model output.** Cited URLs must have been retrieved, quotes
  must occur in the retrieved text, verdicts must meet the evidence rules, and
  spans must slice the original document. Pages that look injected are skipped.
- **SSRF guard.** The fetcher refuses non-public addresses, odd schemes, ports
  and credentials, re-checks every redirect, caps size, and re-checks at connect
  time against DNS rebinding.
- **File guard.** The MCP tool opens only document types, checked on the real
  file behind a link. Readers cap file, page and unpacked size, and refuse XML
  with a DTD. Hidden and deleted Word text never reaches the agents.
- **Keys** come from the environment or a gitignored `.env`, are masked, and
  never appear in logs or errors. Errors never carry document text either.
- **Output.** Renderers escape untrusted text and link only http(s) URLs.

A failing agent becomes a note in the report ("fact-check unavailable") and the
review still returns. Provider calls retry with backoff; structured output is
re-asked once, then raises. The one deliberate hard failure is a rejected API
key, so a bad or empty key gives a clear error instead of an empty "ready"
report. A failing progress send is logged and skipped.

## Known limits

- **Run-to-run variance.** Two runs agree on about 90% of the verdicts they
  share (109 of 121 across three pairs of smoke-set runs, December 2026), and
  each pair had 4-12 claims only one run extracted. On fixed claims the judge
  gave the same verdict 46 of 46 times; rerunning research changed 2 of 46, and
  live search added nothing beyond those. So extraction is the main source. The
  extraction cache, sentence-level claim reuse and the review cache reduce it
  for re-reviews; their effect on agreement is not yet measured.
- **Citation fit.** An excerpt can be relevant without supporting its finding
  (0.66-0.77 judged supportive on the smoke set, before each source was labelled
  with the point it shows; not yet measured since).
- **Unsupported claims.** Statistics and quotes no source backs are caught
  less often than contradicted ones.
- **Sources.** Web pages only; PDFs found online are not read as evidence.
- **Originality.** A heuristic: a model recognises famous lines and can
  misattribute them; close copies are found only for sampled sentences.
- **Latency and cost.** About two minutes, roughly 170,000 tokens and $0.55 in
  model tokens for a 500-700-word article, plus about 30 searches.

The [roadmap](ROADMAP.md) ranks the work to address these.
