# Roadmap

Features and improvements worth building next, roughly in priority order.
Each item says why it matters, using what the first real reviews and the
evaluation runs showed. Contributions are welcome: open an issue first for
anything large.

## Next: reach users

1. **Claude plugin listing.** Claude's directory no longer lists local MCP
   bundles (MCPB), so a Desktop bundle is no longer the route. Second Read now
   ships as a Claude Code plugin (`plugin/`): it starts the server, asks for
   the keys once and stores them securely, and adds a `/second-read:review-draft`
   command. It installs today from this repository's marketplace; submitting it
   to Anthropic's plugin directory is still to do. Claude Desktop users still
   edit a JSON file.
2. **More directory listings.** Second Read is in the official MCP Registry
   (`io.github.sbanthia92/second-read`) and on Glama. Other directories, such
   as mcp.directory, are still to do.

ChatGPT and claude.ai on the web accept only hosted servers, so they need the
remote server under "Later: hosted version".

## Next: quality

3. **Citations that always support the finding.** In the October 2026
   evaluation, about a third of cited sources were judged not to support the
   finding they were attached to. Measured on the smoke set in December 2026:
   0.72-0.77 of cited excerpts judged supportive. Done: evidence is limited to
   the sources the judge relied on, and a source whose quote is not on the page
   is dropped instead of citing another passage. An excerpt support check
   (`SECONDREAD_CITATION_CHECK`) did not raise the judged rate and is off.
   Cause found by reading the 66 of 193 citations that failed in a smoke run of
   18 December 2026: roughly 50 stated one part of a claim with several, about
   10 were too short to name their subject, and about 6 were off topic. Each
   source now says which point it shows, short excerpts carry the sentence
   before them, sources the judge turned down no longer come back, and the
   judge always runs. Next: measure it (scores before this change judged each
   excerpt against the whole finding, so they do not compare), and check the
   judge against hand labels.
4. **Steadier results between runs.** Measured in December 2026: two runs
   agree on about 90% of the verdicts they share, and 4-12 claims per pair are
   extracted by only one run. On fixed claims the judge is steady (46 of 46)
   and search adds almost nothing; rerunning research changed 2 of 46 verdicts.
   So extraction is the main cause. Done: `SECONDREAD_EXTRACTION_CACHE` reuses
   the claims of an earlier review of identical text (opt-in), sentence-level
   claim reuse keeps the claims of unchanged sentences, and the review cache
   (#13) reuses verdicts, searches and pages for unchanged claims for a day,
   says in the report what it reused, and can be bypassed or cleared.
   Next: measure the effect on two-run agreement.
5. **Catch more unsupported claims.** The evaluation caught 2 of 4 planted
   unsupported claims, where a single prompt caught all 4; the December 2026
   smoke run caught 3 of 3. Done: statistics are checked first, and one with no
   source is "unsupported" (must fix) instead of "could not verify". Next:
   measure false alarms, and do the same for quotations.
6. **Stronger rebuttals.** Judged rebuttal quality was 3.75 out of 5, against
   4.5 for a single prompt. Give the devil's advocate more room on the top
   claims and judge its drafts before reporting them.
7. **PDF sources.** Official reports and papers are often PDFs, which the
   fetcher cannot read today. The reader for PDF drafts (`secondread/documents/`)
   could be reused; a `url` that points to a PDF would then work too.

## Next: cost and speed

8. **Cheaper reviews.** Model cost per review fell 27% (to about $0.55 for
    a 500-700-word draft) with prompt caching and the devil's advocate on
    Sonnet. Three other cuts were measured and dropped: lower effort for
    assessing sources, capping deep research by length, and settling claims
    from memory first. The fact-checker's source assessment is now the largest
    cost; next ideas are shorter source excerpts in that prompt and reusing
    pages across claims before searching again. The prompts that only write
    search queries now run on Haiku 5.5 (a twentieth of Sonnet's price; an
    estimated 10% of the model cost, not yet measured). The next experiment is
    source assessment on Haiku 5.5 (`SECONDREAD_CHEAP_PROMPTS`), which could
    cut about a third more if the evaluation holds.
9. **Faster reviews.** About two minutes today. Run more research in
    parallel and stream partial results as they arrive.

## Next: features

10. **Style guide from the MCP tool.** The command line accepts
    `--style-guide`; the `review_document` tool does not yet.
11. **More profiles.** Two more are planned: a report or analyst-note profile
    (number consistency, source checks) and an essay profile.
12. **Save the report as HTML.** The HTML renderer exists for email; expose it
    as a command-line option.
13. **More providers.** Adapters for OpenAI, Brave Search and Exa are in the
    code but switched off. Enable each one after a real review has run
    through it end to end.

## Later: hosted version

14. **Remote MCP server.** Designed [below](#planned-hosted-service): add a URL in Claude,
    ChatGPT or Cursor, sign in with Google, add a key once, get the report by
    email. This makes Second Read usable from claude.ai and ChatGPT without
    installing anything. It needs hosting, a job queue, encrypted key storage
    and email delivery.

## Planned: hosted service

Not built. The design behind item 14, so that ChatGPT and claude.ai on the web
can use Second Read.

- **Shape.** A thin MCP and setup server (Streamable HTTP, OAuth 2.1, Google
  sign-in) that authenticates, enqueues a job and relays status. Workers run
  the same orchestrator and agents as today.
- **Delivery.** MCP Tasks, progress notifications or fire-and-forget, chosen
  from the client's capabilities; the report is always emailed too.
- **Jobs.** Retry transient errors, degrade on a failed agent, email partial
  results at the time cap, de-duplicate double submits by content hash and
  user.
- **Keys.** Entered only on a setup page, validated with a test call, stored
  with envelope encryption under a KMS key, decrypted only in a worker for one
  job, never logged.
- **Data.** Users, encrypted keys and 30-day job metadata, no content.
  Documents, ledgers and reports are deleted after delivery.
- **Limits.** Per-user daily cap, per-job caps, and a circuit breaker on the
  search provider.
- **Needs** hosting, a job queue, a database, a KMS, a search plan and a
  transactional email provider.
- **Trade-off.** No setup for web clients, at the price of running a service
  that holds users' keys, which the local design avoids.

## Evaluation

15. **A fuller evaluation.** Documents 31-40 (the hard set), Second Read
    against the single-prompt baseline, three runs: the first judged, the
    other two scored in code only (about $37). Publish catch rates and false
    alarms with 95% intervals in the README.

## Shipped

- PDF and Word drafts: the MCP tool takes a `path`, and the command line and the
  plugin accept `.pdf` and `.docx` files. Read locally; no OCR for scans.
- Web page (`secondread/web/`): review a draft from a phone or any browser with your
  own keys: paste, upload or link. Not yet run with a real review on a live server.
  Next: a public address.
- Re-check only what changed: within a day, a re-review reuses the verdicts of
  verified and wrong claims that did not change, the counter-evidence for
  unchanged claims, and copy edits for unchanged passages. Claims that were
  unsupported or could not be verified are always checked again. Also fixed: a
  claim about "he" or "it" kept the old name when the subject was renamed in an
  earlier paragraph; and cached verdicts did not record which model gave them, so a review with
  another model reused them. Measured on one
  draft: $0.64 for the first review, $0.31 again unchanged, $0.37 with one
  paragraph edited (`scripts/check_review_cache.py`).
- Pull request fact-check: the plugin's `/second-read:fact-check-pr` checks the
  facts in a PR's description and changed docs, not its code. No new key and no
  setup in the repository. A GitHub Action that runs it on every PR is left out
  for now, because each repository would have to set it up; build it if people
  ask.
- CVE and RFC records (#80): a claim that names a CVE ID or RFC number is checked
  first against NVD's public API or the RFC Editor's record (no new key), which
  counts as the primary source. An unknown ID is flagged; a failed lookup falls
  back to web search. ISO and IEEE standards are out of scope (paywalled).
- Claude Code plugin (#59): `plugin/` bundles the server, pinned to the
  release, with a `/second-read:review-draft` command; keys are asked once and
  kept in Claude Code's secure credential store. Installs from this
  repository's marketplace.
- Review cache controls (#13, part 2): when a review reuses anything, the
  report ends with one line counting reused verdicts, searches and pages and
  claims checked again (also in the JSON report). `secondread review
  --no-cache` and the MCP tool's `use_cache: false` check everything afresh;
  `secondread cache clear` deletes the cache. Cached searches no longer count
  toward a review's search cap (part 1 meant this, but the search wrappers
  hid the cache).
- Review cache (#13, part 1): a re-review within a day reuses fact-check
  verdicts for unchanged claims (no research), and search results and fetched
  pages, from an owner-only local cache in `~/.cache/secondread/review`. "Could
  not verify" verdicts are never reused. On by default;
  `SECONDREAD_REVIEW_CACHE=off` turns it off.
- Search without a Tavily key: when `TAVILY_API_KEY` is not set, search falls
  back to Anthropic's web search tool on the model key. Tavily stays the
  recommended setup. Checked with live searches, not yet with a full review or
  the evaluation.
- Famous quotations: one Sonnet call recognises well-known lines used without
  credit (opinion pieces and design docs), labelled as recognised by the model.
  Claim extraction and copy edit moved to Opus; copy edits on sentences with a
  fact issue are kept with a note instead of dropped. Not yet measured on the
  evaluation set.
- Fact-check fixes from a planted-error review: one reputable source settles a
  disputed number even when other sources confirm other parts; headings that
  contain a number and sentences naming a venue are always extracted (a code
  scan, since the prompt alone did not do it); a changing figure contradicted by a
  possibly older source is "could not verify"; corrections must be stated by a
  cited excerpt. Not yet measured on the evaluation set.
- False alarms measured: 43 true-fact controls in documents 31-40, a
  false-alarm rate and a true-fact verified rate scored in code, the misses
  broken down by stage, Wilson 95% intervals, and a judge-vs-human agreement
  check. First smoke-set numbers: 2 of 13 true facts flagged, 9 of 13 verified.
  The judge's agreement with hand labels is not yet recorded.
- Evaluation on demand in CI: labelling a PR `eval` runs a 3-document live
  smoke set (full pipeline and baseline, judged), capped at $10 by
  `eval run --max-cost`, and posts the numbers against `main` on the PR.
- Cost in dollars: every model call records its model, tier, prompt and agent
  with cache tokens; the report footer shows the model cost, `--cost-breakdown`
  prints it by agent and prompt, and eval results show cost per document.
- Published on PyPI (`second-read`), in the official MCP Registry and on
  Glama.
- A second search, from a different angle, for claims the first pass left open
  (a checkable detail, nothing contradicting, rounds left). Not yet measured:
  compare the `could_not_verify` count in the next evaluation run.
- The evaluation counts a finding on the whole sentence that holds a planted
  phrase, explains each missed fact error by stage, and can score a past run's
  saved reports again for free (`python -m eval rescore`).
- Tool title and annotations on `review_document`, a Privacy section in the
  README, and `SECURITY.md`.
- [`ARCHITECTURE.md`](ARCHITECTURE.md) describes the system; its design
  decisions and trade-offs are in [`design.md`](design.md).
- The README says plainly what its results table compares and what it does
  not show.
