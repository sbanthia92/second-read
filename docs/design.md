# Design decisions

What was chosen, why, and what it costs. The ten that shape the system most
come first; the rest are in the [appendix](#appendix). How the pieces fit is in
[ARCHITECTURE.md](ARCHITECTURE.md). Numbers are from the smoke set (three hard
documents, one run each) unless stated; a difference of one or two items there
is noise.

## Top 10

### 1. Code decides verdicts; the model proposes them

A model can be wrong, manipulated by a page, or simply agreeable, so
deterministic, tested rules decide: "verified" or "wrong" needs a primary
source, two independent sources, or one reputable fetched source nothing
contradicts. Social and user-generated hosts never count. Trade-off: more code,
and rules stricter than a human (a real but weak source ends up "could not
verify").

### 2. Every finding must cite retrieved evidence

The point is checkable claims, not model opinion, so excerpts are validated
against retrieved text and a citation cannot be invented. Trade-off: the tool
cannot flag what it finds no source for, and an excerpt can be on-topic without
supporting the finding (see [the roadmap](ROADMAP.md#next-quality)).

### 3. "Could not verify" is separate from "unsupported"

Absence of evidence is not an error; calling it one would make false alarms the
main output. Unverified claims still block a "Ready" verdict, and the
fact-check is flagged degraded when most page fetches fail. Trade-off: one more
report section, and some real errors land in the lower-severity bucket.

### 4. Local and bring-your-own-key, not hosted

The project never pays for inference, stores no documents, and needs no
accounts, queue or email; hosting can wait until review quality is proven.
Trade-off: setup needs `uv` and two API keys, and ChatGPT and claude.ai on the
web cannot connect, since they accept only remote MCP servers (see
[the planned hosted service](ROADMAP.md#planned-hosted-service)).

The web page keeps the same bargain: it is hosted, but people bring their own
keys, and it needs no accounts, database or email. Keys pass through the server for
each review, so people must trust whoever runs it.

### 5. One public tool, not granular ones

Exposing `extract_claims` or `find_counterevidence` would hand orchestration to
the client. Trade-off: users cannot run one stage alone.

### 6. Hand-written asyncio orchestration, not an agent framework

The control flow (plan, parallel review, reaction round, rules) is the product,
and a framework would hide it; typed Pydantic models keep it legible.
Trade-off: the project owns retry, budgeting and progress code.

### 7. Agents never mutate the ledger

Parallel agents sharing mutable state would race and depend on completion
order. They return `LedgerUpdate`s that the orchestrator applies in a fixed
order. Trade-off: some indirection, and agents cannot see each other's work
until the reaction round.

### 8. Models quote; code locates

Models are unreliable at character offsets. The extractor, copy editor and
structure reviewer return verbatim quotes, found in the document by layered
matching (exact, normalised, trimmed, elided); unlocatable quotes are dropped,
never given an invented span. Trade-off: some valid edits are lost.

### 9. Three model tiers by task

The fact-checker makes most calls, so it runs on the mid tier (Sonnet), as do
the devil's advocate and structure reviewer. Extraction and copy edit run on
Opus: in the 10-document evaluation two of six missed wrong facts were never
extracted, and the copy editor on Haiku caught 63% of planted grammar errors
against 97% for one Opus prompt; on Opus it caught 97% (0.1.7 run) and no
planted wrong fact went unextracted. Prompts that only write search queries run
on Haiku.
Trade-off: three settings, and about $0.04 more per review.

### 10. A seeded-error evaluation with answer keys

Quality needs numbers. Each document carries known defects, including
multi-part claims and claims whose top results are secondary sources, where
research loops should matter most. The harness scores recall, precision,
citation validity, rebuttal strength, cost and latency against a single-prompt
baseline. Trade-off: runs cost real money, so they run by hand.

## Appendix

### Evidence and trust

**A source counts only if its quote is found.** The assessment names a verbatim
quote per source; code accepts it if it is on the page, if its "..." pieces
appear in order, or if one sentence holds 80% of its words and every number.
Otherwise the source is dropped (the old fallback cited a passage that might
not back the finding). Trade-off: loose paraphrases are lost; in two smoke runs
it dropped no source.

**Disputed numbers, changing figures and corrections are checked in code.** A
claim number is contested only if a supporting excerpt states the claim's own
value; a changing figure (forecast, standing, running total) is "could not
verify", not "wrong"; a suggested correction is kept only if a cited excerpt
states every new number. A code scan (`extractor/scan.py`) adds numbered
headings and "at a named place" sentences, at most six per document. Why: a
400-word article with 8 planted errors (December 2026) hit all of these.
Trade-off: a right correction no excerpt states verbatim is lost, and
time-sensitivity is the model's call.

**A wrapped line does not end a sentence.** Hard-wrapped drafts and HTML source
break lines mid-sentence, which cut claims and cited excerpts in half ("...are
looked up at NVD and the") and made true claims look unconfirmed. In a draft, a
line of 40 characters or more inside a paragraph is read as wrapped; in a page,
only block elements, `<br>` and `<pre>` break lines. Trade-off: two deliberate
long lines with no full stop are read as one, and plain-text pages and `<pre>`
blocks are still split at every line.

**Part-by-part verification.** Confirming one detail says nothing about the
rest of the sentence, so every material part must be verified. Trade-off: extra
judge output and more unverified claims.

**Second look and second angle.** Before giving up, a claim is checked against
pages already fetched for other claims (no search cost). A claim with an open
checkable detail and rounds left gets one more search from a new angle (one
model call, one search); a claim one source already contradicts does not.
Trade-off: a little extra cost on those claims.

**Official records for CVE IDs and RFC numbers.** A regex finds them, and the
NVD or RFC Editor record is assessed before any search and counts as primary,
so exact scores, versions and obsolete status come from the source of record.
Only those two hosts are queried, with no key; ISO and IEEE are left out
(paywalled). Trade-off: a claim naming an ID costs one assessment call even
when the record does not settle it, and a very large NVD record falls back to
search.

**Pull request checks are a plugin command, not a server feature.**
`/second-read:fact-check-pr` runs a script that picks the text (description,
plus whole changed paragraphs, list items and table rows in docs), then calls
`review_document` as is. The server needs no GitHub access or token, and code,
not the model, decides what is checked. Trade-off: it works only in Claude Code,
and the review still pays for the counter-case and copy edits that the command
does not show.

**Excerpt support check, off by default.** `SECONDREAD_CITATION_CHECK=on` adds
one call per claim asking whether each excerpt states or contradicts the fact.
A strict Haiku version dropped wrong facts caught from 13/14 to 10/14; a relaxed
Sonnet version kept 13/14 but did not raise citation support (0.72 vs 0.77,
overlapping intervals). Trade-off: about $0.05 per document for no measured
gain, so it stays off.

**Each source says what it shows.** A claim often has several parts and one
excerpt rarely states them all, so a list of sources under a finding looked
unsupportive even when it was sound. The judge and the devil's advocate name the
one point each excerpt states; a source with no such point is not cited, and
code blanks a label holding a number the source does not. Trade-off: the label
is the model's wording, and citation support is now judged against it, so older
scores do not compare.

**The final judge is outside the claim's token allowance.** Research that spent
the allowance used to skip the judge, so 6 claims in one smoke run got verdicts
with no part-by-part check. The job's budget still applies. Trade-off: one more
call on those claims.

**A statistic with no source is a must-fix.** A share, ratio or multiple that
nothing found states, in a passage that links to nothing, is "unsupported"
rather than "could not verify". The author's own measurements are left out.
Trade-off: a true but obscure figure can be flagged, which is why the message
asks for a source and does not call it wrong.

### Orchestration

**A shared claim ledger instead of agents passing text.** Findings tie to claim
IDs and spans, so conflicts are found by span overlap, not by reading prose.
Trade-off: everything must carry accurate spans.

**Model-written plan, code-checked.** The model can deepen or skip work for a
number-heavy draft or a design doc; code keeps it inside the profile and
budget, with a default plan as fallback. Trade-off: one strong-tier call per
review, and plans vary between runs.

**A reaction round, capped hard.** The two research agents often disagree; one
re-check and one debate on the top three claims resolves most of it.
Trade-off: extra calls and latency, bounded by the caps.

**Conflict rules as pure functions.** Easy to test, trace and explain, and they
never touch document text. Trade-off: fixed rules cannot weigh nuance.

**Structured output via tool calls, with one re-ask.** Current Claude models
reject a forced `tool_choice`, so the adapter uses `auto` plus an instruction,
validates, re-asks once, then raises. Numeric fields are clamped in code.
Trade-off: occasional extra calls.

### Models and cost

**Originality is code plus one model call for famous lines.** Search and
similarity are cheap and reproducible but missed well-known lines (57% caught
vs 100% for a single prompt; 86% with the call, 0.1.7 run). Code keeps only
confident answers that name an author. Trade-off: about a cent per review, and
the model can misattribute, so findings stay low-severity and heuristic.

**Budgets are the guard against real cost.** A 745-word article measured
144,000 tokens, 43 model calls, 26 searches and $0.66 in model tokens
(December 2026). Job and per-claim caps stop a long or hostile document running
up a bill. Trade-off: deep research only on the most important claims.

**Cost is counted per call, in dollars.** Each call records model, tier, prompt
tag, agent and cache tokens; a dated price table turns them into dollars, and
an unpriced model makes cost unknown, never $0. Summing tokens across tiers hid
where money went. Trade-off: the price table is kept by hand, and search cost
is an estimate.

**Cost cuts are measured one at a time.** Each cut sits behind a setting and is
kept only if wrong facts caught drop by at most one, false alarms do not rise,
and citation support holds. Before: $0.749 model cost per document, 12/14 wrong
facts, 2/13 false alarms, 0.77 citation support.

| Change | Model $/doc | Wrong facts | False alarms | Citation support | Kept |
|---|---|---|---|---|---|
| Prompt caching | $0.653 (-13%) | 14/14 | 1/13 | 0.76 | yes |
| Low effort for assessing evidence | $0.601 (-8% vs caching) | 12/14 | 0/13 | 0.85 | no |
| Devil's advocate on Sonnet | $0.546 (-16% vs caching) | 13/14 | 1/13 | 0.77 | yes |
| Deep research scaled to length | $0.501 (-8% vs Sonnet advocate) | 11/14 | 2/13 | 0.77 | no |
| Memory first | $0.505 (-8% vs Sonnet advocate) | 13/14 | 0/13 | 0.68 | no |

Trade-off: three documents catch only large changes.

**Prompt caching, on by default.** The system prompt and tool schema carry a
cache breakpoint, so repeated fact-check and devil's-advocate calls read them
at a tenth of the input price; document and retrieved text are never cached.
Trade-off: a 25% surcharge on each cache write, repaid by the second call
within five minutes.

**Devil's advocate on Sonnet, on by default.** Its cost fell from about $0.25
to $0.09 per document, with judged rebuttal strength unchanged at 4.50 of 5.
Trade-off: wrong facts caught were 13 of 14, within the one-fact limit;
`strong` brings Opus back.

**Result of the cost round.** Model cost per document went from $0.749 to
$0.546 (-27%), or $0.973 to $0.797 with search (-18%): about $0.55 plus about 30
searches for a ~700-word article. The $0.30-0.50 target is not met, because
source assessment and verdicts are now most of the bill and the cuts that
reduced research depth lost catches.

### Re-review

**Sentence-level claim reuse.** On re-review, a sentence whose text is
unchanged reuses its stored claims instead of re-extracting on the strong tier,
which also keeps unchanged sentences from coming back with different claims.
Claims that borrow terms from earlier sentences are reused only if that context
is unchanged. Trade-off: the context test is a heuristic, multi-sentence claims
and scanned headings are re-extracted, reuse ignores profile and focus, and
stored claims stay on disk until the folder is deleted.

**Review cache.** For 24 hours by default, a re-review reuses search results,
fetched pages, verdicts, counter-evidence and copy edits for the parts of the
draft that did not change, from owner-only local files. Structure, the plan,
the counter-case's final write-up, conflict rules and the report always re-run,
and the report says what was reused. `--no-cache` or `use_cache: false` bypass
it, and evals turn it off. Why: repeated work costs money, and a new search can
surface different evidence, most of the variance left once claims are reused.
Measured when only verdicts, searches and pages were reused (PR #60, December 9,
2026): a second review of the same draft cost $0.40 against $0.72 (about 45%
less), with fact-check tokens 205K to 89K and searches 22 to 6. With the wider reuse (PR #92, December 26, 2026; one draft,
one run): $0.64 for the first review, $0.31 again unchanged (52% less) and
$0.37 after editing one paragraph (42% less), with 39, 8 and 8 searches.

**Only settled claims are reused.** An unchanged verified or wrong claim keeps
its verdict; an unsupported or could-not-verify claim is checked again on every
review. "Unchanged" covers what the claim refers to: "He won 5 Ballon d'Ors"
leans on the nearest earlier sentence that names Messi, in any paragraph, and an
edit anywhere from there to the claim checks it again. If the reference cannot
be traced, everything before the claim counts. Trade-offs: a draft with many open
claims saves less, and a later sentence that changes what a claim means does not
trigger a new check.

**Copy edits are kept per passage.** Only changed paragraphs, headings and list
items go to the model for editing, with the whole draft as context. A first
review sends the same prompt as before. Trade-off: a consistency fix that spans
changed and unchanged passages can be missed.

### Product shape

**Anthropic and Tavily, with Anthropic web search as fallback.** That pair is
what real reviews have run through; one key is enough to start, since search
falls back to Anthropic's web search tool (one cheap call per search, snippets
from citations). OpenAI, Brave and Exa adapters exist but stay off until a real
review has run through each. Trade-off: fewer choices, and a weaker
originality check without Tavily; the fallback is not yet checked with a full
review.

**A Claude Code plugin pinned to the release, not a Desktop MCPB bundle.**
Claude's directory no longer lists local bundles, and a plugin asks for the
keys once and keeps them in Claude Code's secure credential store. Trade-off:
Claude Desktop users still edit JSON, and the plugin's pin must be bumped each
release (`tests/test_plugin.py` fails until it is).

**One report model, three renderers.** `ReportView` decides order, grouping,
quoting and link safety once; markdown, HTML and text only format. Trade-off: a
new section touches the view and every renderer.

**Files are read on the user's machine, as text.** `review_document` takes a
`path`, so a PDF or Word draft is not copied out by the calling model, which
costs tokens and can alter the draft. Both formats become plain text with
Markdown headings and lists, the shape every agent already reads. Word files are
parsed with the standard library; PDFs with pdfminer.six (MIT, pure Python),
whose layout step keeps columns and paragraphs apart. Because a model picks the
path, only document types are opened, judged by the real file behind a link.
Trade-off: no OCR, PDF tables lose their shape, and pictures are ignored.

### Quality and testing

**All tests run offline on fakes.** Fast, free and deterministic; `FakeLLM`
scripts replies by prompt tag, and live tests are skipped by default.
Trade-off: fakes can drift from real providers.

**False alarms are scored in code, against marked true facts.** Calling a true
fact wrong is worse than a miss, so hard documents carry 43 `true_fact`
controls, and a fact finding on one counts as a false alarm without a judge.
Rates carry Wilson 95% intervals, and judge decisions are recorded for a
Cohen's kappa check. Trade-off: the controls are a sample, and labels need a
human.

**A live smoke run on demand, capped in dollars.** Labelling a PR `eval` runs
three hard documents through the pipeline and baseline, judged, capped at $10
and 30 minutes; the full set (40 x 3) is too expensive per push. Trade-off: it
catches only large regressions, so it is advisory.
