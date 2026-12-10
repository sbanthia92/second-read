# Architecture

How Second Read is built, why it is built that way, and what each choice costs.
This describes the code as it is today. A hosted service is planned but not
built; it is described near the end. The last part of this file is the
reference for the shared types in `secondread/contracts/`.

## What it is

A document reviewer that runs on the user's machine with the user's own API
keys. It takes a draft (text or a public URL) and returns one report: facts
checked against retrieved sources, the strongest evidence-backed counter-case,
structure and copy edits, and originality notes. It is reachable two ways:

- an MCP server over stdio with one tool, `review_document`
  (`secondread/mcp_local/`), for Claude Code, Claude Desktop and other local
  MCP clients;
- a command line, `secondread review` (`secondread/cli/`).

Both call the same function, `secondread.pipeline.run_review`. Nothing is
hosted, nothing is stored after a review, and no data goes to the project's
author. Document text goes to the model provider (Anthropic) and claim-derived
search queries go to the search provider (Tavily), both under the user's keys.

## Non-goals

- **Writing for the user.** Agents critique and verify; they never draft or
  rewrite the argument.
- **Granular public tools.** No `extract_claims` or `find_counterevidence`;
  exposing them would hand orchestration to the client.
- **Hosted models.** The project never pays for inference; users bring their
  own keys.
- **Guaranteed plagiarism detection.** The originality check is a heuristic and
  is labelled as one.
- **Auto-publishing or posting.** Out of scope.

## System overview

```
        CLI                      MCP client (Claude Code / Desktop / Cursor)
   secondread review                       │ stdio
        │                                  ▼
        │                       mcp_local.server  (review_document)
        │                          validate · fetch URL · word cap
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
code decide.** Agents return findings and ledger updates; they never mutate
shared state. Models propose verdicts, plans and quotes; code validates each
one against the retrieved evidence and the guardrails before it counts.

## Package map

| Path | Responsibility |
| --- | --- |
| `secondread/contracts/` | Pydantic models, Protocols and errors every package codes against. Changing it touches everything. |
| `secondread/pipeline.py` | `run_review`: the single entry point both front ends call. |
| `secondread/orchestrator/` | Classification, planning, parallel dispatch, reaction round, conflict rules, report assembly, progress, key-rejection watch. |
| `secondread/agents/<name>/` | One package per agent: extractor, factcheck, devils_advocate, copyedit, structure, originality. |
| `secondread/providers/` | Adapters: `llm/` (Anthropic, OpenAI), `search/` (Tavily, Anthropic web search, Brave, Exa), `fetch/` (HTTP with SSRF protection and text extraction). |
| `secondread/registry.py` | Real wiring from environment variables. Offers Anthropic, with Tavily search or, without a Tavily key, Anthropic web search. |
| `secondread/report/` | One format-neutral view model, three renderers (markdown, HTML email, plain text). |
| `secondread/cli/`, `secondread/mcp_local/` | The two entry points. |
| `secondread/testing/` | Fakes for every protocol and sample data; all tests use these. |
| `eval/` | Seeded documents with answer keys, harness, baselines, metrics. |

## How a review runs

`Orchestrator.review` runs one job end to end. Each stage reports a
`ProgressStep` that the MCP server relays as progress notifications.

1. **Classify.** A cheap-tier call picks a profile (`opinion` or `design_doc`)
   unless the caller named one; a heuristic is the fallback if the call fails.
2. **Extract.** The claim extractor splits the document into a thesis,
   supporting claims and checkable factual claims, each with an exact span and
   an importance score, and a `standalone` restatement that can be researched
   out of context. Long documents are chunked. This runs first because
   everything else reads the ledger it fills.
3. **Plan.** A strong-tier call proposes an execution plan: which agents run,
   which claims get deep research, and each claim's budget. `validate_plan`
   checks it in code (allowed agents for the profile, at most 3 research
   iterations per claim, budgets summing within the job) and replaces an
   invalid plan with `default_plan`. Number-heavy documents get more deep
   claims (12 instead of 8).
4. **Review in parallel.** The planned agents run concurrently against one
   read-only ledger snapshot. Their results are applied afterwards in a fixed
   order (`AGENT_ORDER`), so the outcome does not depend on which agent
   finishes first.
5. **React.** If the devil's advocate retrieved evidence that contradicts a
   claim the fact-checker verified, that claim is re-checked once. Then, for
   the top 3 claims by importance where the two still disagree, each side
   answers the other's evidence once and the orchestrator rules.
6. **Resolve.** Pure functions in `orchestrator/conflicts.py` settle what is
   left (see below), then findings are ranked.
7. **Report.** `assemble` builds a `Report`; renderers turn it into markdown
   for the tool result, and HTML or plain text for email.

A job has hard caps: 400,000 tokens, 60 search calls and 600 seconds by
default. Every agent charges one shared `BudgetMeter` for each model, search
and fetch call. Hitting the time limit returns partial results with a note.
When budget runs short, lower-importance claims get a single search or are
marked `unchecked`; the job does not fail.

### The report

`Report` is structured data, rendered to markdown (the tool result), HTML (for
email) and plain text. Sections, in order:

1. **Verdict line:** one sentence on readiness, with counts by severity. Any
   claim the fact-checker could not confirm turns it into "Needs fact-checking":
   never "Ready" or "no factual problems found".
2. **Must fix:** factual errors and unsupported claims, each with the quoted
   span, the problem and its sources. **Could not verify** sits beneath it at
   lower severity.
3. **Strongest counter-case:** the devil's advocate's top three rebuttals, each
   with sources and the claim it targets.
4. **Should fix:** structure findings.
5. **Polish:** copy edits, grouped.
6. **Originality notes:** possible matches, labelled heuristic.
7. **Appendix:** the claim ledger with verdicts and sources, then a footer with
   usage and degradation notices.

## The agents

| Agent | Does | Model tier | Notes |
| --- | --- | --- | --- |
| Extractor | Claims with spans and importance | strong | Asks for verbatim quotes and locates them in code; a code scan adds headings with a number and venue sentences. |
| Fact-checker | Verdict per factual claim, with cited evidence | mid | Bounded research loop per claim; code enforces the evidence rules. |
| Devil's advocate | Strongest opposing case from retrieved counter-evidence | mid | Same bounded loop; opinion and design-doc prompt variants. |
| Copy editor | Line edits that keep the author's voice | strong | Verbatim quote plus replacement; unlocatable edits are dropped. |
| Structure reviewer | Flow, order, missing sections, gaps | mid | One call over the whole document; long ones reduced to an outline. |
| Originality checker | Near-matches online, and well-known lines used without credit | mid (one call) | Search and similarity are code (opinion pieces only); one model call recognises famous lines (every profile). |

Classification of the profile runs on the cheap tier and planning and debate
rulings on the strong tier. Default models: Claude Haiku 4.5 (cheap), Sonnet
5.5 (mid) and Opus 5.5 (strong). Each tier can be overridden with `SECONDREAD_MODEL_CHEAP`, `_MID`
and `_STRONG`.

### The research loop

The fact-checker and the devil's advocate share one idea: a bounded loop per
claim, not a single search. Each iteration plans queries, searches, fetches the
most promising pages, pulls out the passages that match the claim, and has the
model assess each source. The loop then stops, refines the query, or follows a
link to the primary source it found. It ends when a primary source settles the
claim, when two independent sources agree, when the model says more research
will not help, when the budget runs out, or at three iterations.

The fact-checker then makes one judge call that proposes a verdict. **Code
decides whether the verdict stands.** "Verified" or "wrong" needs a primary
source, two independent sources, or one reputable fetched source that nothing
retrieved contradicts. Social and user-generated hosts never count. A claim is
verified only if every checkable part is. When sources exist but do not back
the claim, it is "unsupported" (must fix); when no adequate source was found,
it is reported as "could not verify" at lower severity, because failing to find
a source is not evidence of an error. Before giving up, a claim gets a "second
look" at pages already fetched for the document's other claims, which costs no
search calls. A claim that carries a checkable detail (a number, date or name),
that the first pass left open (not settled, and nothing contradicting it), and
that has rounds left under the three-round cap also gets one more search from a
different angle: the model proposes a new query aimed at the unconfirmed part, and
code skips it if it only repeats an earlier one. It costs one model call and one
search, only on those claims, and a failure there leaves the first pass's result
standing. A claim that one source already contradicts does not get it, because it
needs a second source, not a new angle. The evidence attached to a finding is limited to the sources the
judge says it relied on, and a source counts only if the quote the model gave
for it is on the page (see "A source counts only if its quote is found").

### Conflict rules

Applied after the reaction round, as pure functions over the ledger that return
a new ledger plus the decisions taken (IDs and reasons only, never document
text):

- a copy edit on a span flagged wrong or unsupported is kept with a note that
  the sentence has a fact issue to fix first (it used to be dropped, which hid
  real typo fixes); one on borrowed or quoted text is dropped;
- a rebuttal that attacks a verified claim is kept only if it targets the
  interpretation, not the fact;
- findings from two agents on the same span merge into one with both reasons;
- a rebuttal with no retrieved source is downgraded to "consider";
- ranking: factual error > unsupported > strong rebuttal > structure > style >
  consider.

## Trust boundaries and security

The threat model: documents and fetched web pages are written by strangers and
may contain instructions aimed at the reviewer.

- **Untrusted text only in user messages.** Document text, claims, snippets and
  pages go inside delimited blocks (random-nonce markers, or `<untrusted_*>`
  tags with look-alikes neutralised) in user messages, never in system
  prompts. System prompts tell the model to treat the blocks as data.
- **Models cannot act.** Agents have read-only tools: search, fetch, read. A
  malicious page can waste budget but cannot send, write or change anything.
- **Code re-validates model output.** Cited URLs must be ones the loop
  retrieved, quoted excerpts must occur in the retrieved text, verdicts must be
  settled by the evidence, and claim spans must slice the original document.
  Pages that look like they carry injected instructions are skipped.
- **SSRF.** The fetcher refuses non-http(s) schemes, credentials in URLs,
  unusual ports, localhost, numeric-host tricks, and any host that resolves to a
  non-public address (including IPv6 forms embedding IPv4). Every redirect hop
  is re-checked, redirects and body size are capped (counted after
  decompression), and the check repeats at connect time against the vetted IP
  to close the DNS-rebinding gap.
- **Keys.** Read from the environment or a gitignored `.env`. Held in masked
  `Secret` objects, absent from `repr`, logs and error messages. Error
  messages never contain document text either.
- **Output.** Renderers escape all untrusted text and link only http(s) URLs.
- **Rejected keys surface.** `authwatch` records the first provider
  `AuthError` during a job and raises it at the end, so an invalid or
  out-of-credit key produces a clear error instead of an empty "ready" report.

## Failure handling

An agent that raises or reports an error becomes a note in the report
("fact-check unavailable"); the job still returns a report. Provider failures
retry with backoff. Structured-output failures are re-asked once, then raise
`SchemaError`. The one deliberate exception is a rejected key, which fails the
job (above). Progress reporting can never break a review: a failing progress
send is logged and skipped.

## Design decisions and trade-offs

Each entry says what was chosen, why, and what it costs.

### Evidence and trust

**Code decides verdicts; the model proposes them.**
Why: a model can be wrong, manipulated by a page, or simply agreeable. The
evidence rules are deterministic and testable, so "verified" always has a
source behind it. Cost: more code, and rules that can be stricter than a human
reader (a claim with a real but weak source ends up "could not verify").

**Every finding must cite retrieved evidence.**
Why: the point of the tool is checkable claims, not model opinion. Excerpts are
validated against retrieved text so a citation cannot be invented. Cost: the
tool cannot flag what it cannot find a source for, and a retrieved excerpt can
still be on-topic but not supportive (see "Citations that always support the finding" in `ROADMAP.md`).

**Disputed numbers, changing figures and corrections are checked in code.**
Three rules sit on top of the judge's proposal. (1) For a claim whose dispute is
about a number, code decides whether it is contested: a claim number is
disputed when a contradicting excerpt gives a different number of the same
kind (a score for a score, a five-digit figure for a five-digit figure), and it
is contested only if a supporting excerpt states the claim's own value. Sources
that confirm the date or the score no longer stop one reputable source from
settling a wrong vote count or attendance. (2) The judge marks a disputed
figure that changes over time (a forecast, probability, standing or running
total) as time-sensitive; such a claim is "could not verify", not "wrong",
because the source may predate the draft. (3) A suggested correction is kept
only if a cited excerpt states every new number in it; otherwise the finding
asks the author to correct the claim from the cited sources without
suggesting a value. Names are not compared: an earlier version also required
new names, and dropped a correct fix whose wording ("PostgreSQL's") did not
match the excerpt. Why: a 400-word news
article with 8 planted errors (December 2026) showed all three failures, plus
two errors in a heading and a venue that were never extracted. Asking the
extractor model for those in its prompt was not enough, so a code scan
(`extractor/scan.py`) adds any standalone heading with a number ("EQUALS 1980
DISASTER") and any sentence that places something "at" a named place ("a
defeat at Old Trafford") as a factual claim when no extracted claim covers it
(at most six per document).
Cost: a correction the judge got right but no excerpt states verbatim is lost,
and whether a figure is time-sensitive is the model's call.

**A source counts only if its quote is found.**
The assessment names a verbatim quote for each source it calls supporting or
contradicting. Code accepts it if it is on the page (case and whitespace
aside), if its "..." pieces all appear in order, or if one sentence of the page
holds at least 80% of its words and every number in it (that sentence is then
cited). Otherwise the source is dropped and the research step says so. Why:
the old fallback cited the page's first matching passage, which might not back
the finding. Cost: a source the model paraphrased loosely is lost. On the
smoke set this dropped no source in two runs, so it changed no catches.

**An excerpt support check exists but is off by default.**
`SECONDREAD_CITATION_CHECK=on` adds one call per claim after the judgment
(`factcheck.support`): does each excerpt, read with its source's title, state
the claim's fact or contradict a specific part of it? Sources that fail are
removed before the evidence rules run, so a verdict that loses its sources
becomes "could not verify". Measured on the smoke set against main ($0.546
model cost per document, wrong facts 13/14, false alarms 1/13, judged citation
support 106/137 = 0.77):

| Check | Model $/doc | Wrong facts | False alarms | Citation support | Kept |
|---|---|---|---|---|---|
| Haiku, strict ("the excerpt itself states the fact") | $0.566 | 10/14 | 0/13 | 101/136 (0.74) | no |
| Sonnet, title counts as context, drop only clear misses | $0.559 | 13/14 | 1/13 | 112/156 (0.72) | no (off by default) |

The strict version rejected one-sentence excerpts that did contradict the
claim ("106'" against a claimed 109th minute) because they did not name the
event, which left three wrong facts at "could not verify". The relaxed version
kept every catch but did not raise judged citation support (the intervals,
0.70-0.84 and 0.64-0.78, overlap), so it does not earn its cost (about $0.05
per document) and stays off. Three documents and one run each: these numbers
cannot show a change of a few points either way. The judge's own reliability
on citations is not yet known (its agreement with hand labels is unrecorded).

**"Could not verify" is separate from "unsupported".**
Why: absence of evidence is not an error, and calling it one would make false
alarms the main output. Cost: one more section in the report, and some real
errors land in the lower-severity bucket. To keep that bucket from reading as
a pass, unverified claims still block a "Ready" verdict (a pre-publication
draft's new facts often have no coverage yet, so this is the normal case), and
when most fact-check page fetches fail the fact-check is flagged degraded,
because verdicts then rest on search snippets alone.

**Part-by-part verification.**
Why: confirming "the club chartered a plane" says nothing about "the next day".
Requiring every material part to be verified stops one confirmed detail from
carrying a whole sentence. Cost: extra judge output and more claims end up
unverified.

### Orchestration

**Hand-written asyncio orchestration, not an agent framework.**
Why: the control flow is the product (plan, parallel review, reaction round,
rules), and a framework would hide it. Typed Pydantic models keep it legible.
Cost: the project owns retry, budgeting and progress code that a framework
would provide.

**Agents never mutate the ledger.**
Why: parallel agents sharing mutable state would race, and results would depend
on completion order. They return `LedgerUpdate`s; the orchestrator applies them
in a fixed order. Cost: a little indirection, and agents cannot see each
other's work until the reaction round.

**A shared claim ledger instead of agents passing text.**
Why: findings are tied to claim IDs and character spans, so conflicts are
detected by span overlap rather than by reading prose. Cost: everything must
carry accurate spans, which drives the quote-and-locate design below.

**Model-written plan, code-checked.**
Why: the model can see that a document is number-heavy or a design doc and skip
or deepen work; code keeps it inside the profile's allowed agents and the job
budget, and falls back to a default plan if it is invalid. Cost: one strong-tier
call per review, and plans vary between runs.

**A reaction round, capped hard.**
Why: the two research agents often disagree about the same claim, and one
re-check plus one debate exchange on the top three claims resolves most of
that. Cost: extra calls and latency. Caps (one re-check per claim, three
debates, three research iterations) keep the cost bounded.

**Conflict rules as pure functions.**
Why: they are easy to test, trace and explain, and they never touch document
text. Cost: fixed rules cannot weigh nuance a human editor would.

### Models and cost

**Three model tiers by task.**
Why: the fact-checker makes most of a review's model calls, so it runs on the
mid tier (Sonnet), as do the devil's advocate and the structure reviewer.
Claim extraction and copy edit run on the strong tier (Opus): in the
10-document evaluation two of six missed wrong facts were never extracted, and
the copy editor on Haiku caught 63% of planted grammar errors against 97% for a
single Opus prompt. On Opus the copy editor caught 97% in the 0.1.7 run, and no
planted wrong fact went unextracted. Each adds about a cent per review. Planning and debate
rulings stay on Opus; profile classification stays on Haiku. The devil's
advocate ran on the strong tier until a smoke-set measurement showed Sonnet
matched it (below). Cost: three model settings to configure, and about $0.04
more per review than with extraction and copy edit on Haiku.

**The originality check is code, plus one model call for famous lines.**
Why: sampling, exact-phrase search and similarity scoring are deterministic,
cheap and reproducible, but they missed well-known lines a model recognises
from memory (Second Read caught 57% of planted borrowed sentences against 100%
for a single prompt; 86% after this change, in the 0.1.7 run). One Sonnet call (`originality.quotes`) now lists
sentences that reproduce a well-known line, with author and work; code keeps
only confident answers that name an author, skips sentences that already
credit that author, quotes only the draft's own sentence, and labels the
finding "recognised by the model; not found online". The web search runs for
opinion pieces only; the quote check runs for design docs too. Cost: about a
cent per review, and a model can misattribute or over-recognise a line, so
the finding stays low-severity and heuristic.

**Structured output via tool calls, with one re-ask.**
Why: current Claude models reject a forced `tool_choice`, so the adapter
requests the tool with `auto` plus an instruction, validates against the
Pydantic model, re-asks once, then raises. Numeric fields are left unbounded in
the schema and clamped in code, so a slightly out-of-range reply degrades
instead of failing validation. Cost: occasional extra calls.

**Models quote; code locates.**
Why: models are unreliable at character offsets. The extractor, copy editor and
structure reviewer ask for verbatim quotes and find them in the document with
layered matching (exact, normalised, trimmed, elided). Quotes that cannot be
located are dropped rather than given an invented span. Cost: some valid edits
are lost when a quote does not match.

**Whole review costs real money, and the budgets are the guard.**
A review of a 745-word article measured 144,000 tokens, 43 model calls and 26
searches, and $0.66 in model tokens (December 2026 prices). Job and per-claim
caps keep a long or hostile document from running up a bill. Cost: deep
research is limited to the most important claims.

**Cost is counted per call, in dollars.**
Each model call records its model, tier, prompt tag and agent (the tag's
prefix) with uncached input, output, cache-read and cache-write tokens, in
`Usage.lines`. A price table in `secondread/contracts/pricing.py`, with the
date it was checked, turns lines into dollars; thinking tokens are billed as
output and the API already counts them there. A model missing from the table
makes the cost unknown, never $0. The report footer shows the model cost,
`secondread review --cost-breakdown` prints it by agent, tag and model, and the
eval results show cost per document and the top prompt tags. Why: summing
tokens across Haiku, Sonnet and Opus hid where the money went. Cost: the price
table must be kept current by hand, and search cost is an estimate (one
Tavily credit per search) because plans differ.

Measured split of that review: fact-check $0.31 (assessing sources alone
$0.23, 17 calls), devil's advocate on Opus $0.30, planning $0.04, extraction
and copy edit $0.02. By model: Opus $0.34, Sonnet $0.30, Haiku $0.02.

**Cost cuts are measured one at a time on the smoke set.**
Each candidate sits behind a setting and is kept only if, on the 3-document
smoke set (one run, full pipeline, judged), wrong facts caught drop by no more
than one, false alarms do not rise, and citation support holds. Three documents
are noisy: a difference of one or two items is not a real difference. The
"before" is main at dc5f631: $0.749 model cost per document ($0.973 with
search), wrong facts 12/14, false alarms 2/13, citation support 112/146 (0.77).

| Change | Setting | Model $/doc | Wrong facts | False alarms | Citation support | Kept |
|---|---|---|---|---|---|---|
| Prompt caching | `SECONDREAD_PROMPT_CACHE` | $0.653 (-13%) | 14/14 | 1/13 | 130/172 (0.76) | yes, on by default |
| Low effort for assessing evidence | `SECONDREAD_ASSESS_EFFORT=low` | $0.601 (-8% vs caching) | 12/14 | 0/13 | 134/158 (0.85) | no |
| Devil's advocate on Sonnet | `SECONDREAD_DEVILS_ADVOCATE_TIER=mid` | $0.546 (-16% vs caching) | 13/14 | 1/13 | 106/137 (0.77) | yes, on by default |
| Deep research scaled to length | `SECONDREAD_DEEP_BY_LENGTH=on` | $0.501 (-8% vs Sonnet advocate) | 11/14 | 2/13 | 112/146 (0.77) | no |
| Memory first | `SECONDREAD_MEMORY_FIRST=on` | $0.505 (-8% vs Sonnet advocate) | 13/14 | 0/13 | 105/155 (0.68) | no |

*Prompt caching.* The system prompt (instructions plus the tool schema, which
renders before it) carries a cache breakpoint, so the many fact-check and
devil's-advocate calls that share a prompt read it at a tenth of the input
price. Document and retrieved text are never cached. In the smoke run 221,000
input tokens were cache reads and 15,000 cache writes, against 217,000
uncached. Caching does not change what the model sees, so the quality
differences above are run-to-run noise. Cost: a 25% surcharge on each cache
write, paid back by the second call with the same prompt within five minutes.

*Low effort for assessing evidence* (measured against main with caching:
$0.653, 14/14, 1/13, 0.76). `factcheck.assess` and `devils_advocate.assess`
ran at `low` instead of `medium`. Model cost fell 8%, but all of it came from
the devil's advocate ($0.128 to $0.077 per document); the fact-checker's
assessment cost did not move ($0.221 to $0.227), and wrong facts caught fell by
two, past the one-fact limit. Dropped; the setting stays (default `medium`).
Extraction already runs on Haiku without thinking, so there was no "no thinking
for extraction" change to make.

*Devil's advocate on Sonnet* (against main with caching). Every
devil's-advocate call moved from Opus to Sonnet. Its cost fell from about
$0.25 to $0.09 per document; judged rebuttal strength stayed at 4.50 of 5 and
weak arguments rebutted stayed at 2 of 3. Wrong facts caught were 13 of 14,
within the one-fact limit (the devil's advocate does not decide fact verdicts,
so this is run-to-run noise). Kept, and on by default; `strong` brings Opus
back. The judging step of this run stalled on a connection and was redone on
the saved reports (`eval rescore --judge`), so its timing is not recorded.

*Deep research scaled to length* (against main with caching and the Sonnet
advocate: $0.546, 13/14, 1/13, 0.77). Deep research was capped at one claim per
150 words (at least two), so the ~500-word smoke documents got three deep
claims instead of up to eight. Model cost fell 8%, but wrong facts caught fell
by two and false alarms rose by one. Two of the misses were wrong numbers left
at "unsupported" after the single search a non-deep claim gets: the extra
rounds are what settle them. Dropped; the setting stays (default off).

*Memory first* (against the same main). Before research, one Sonnet call
(`factcheck.triage`) marks the deep-research claims that are well-known facts
the model is confident are true; those get one research round instead of the
deep loop. Every claim is still searched and every verdict still comes from
retrieved evidence, so the report does not change (skipping research outright
would leave claims unchecked and mark the review partial). Model cost fell 8%,
wrong facts held at 13 of 14 and false alarms fell to 0 of 13, but judged
citation support fell from 0.77 to 0.68 (95% intervals 0.70-0.84 and
0.60-0.75, which overlap slightly). Thinner research behind demoted claims is
a plausible cause. Dropped under the citation rule; the setting stays
(default off).

**Result of the cost round.** Kept: prompt caching and the devil's advocate on
Sonnet. Model cost per document on the smoke set went from $0.749 to $0.546
(-27%), and from $0.973 to $0.797 with search (-18%). For a ~700-word article
that is about $0.55 in model tokens plus about 30 searches. The $0.30-0.50
target is not met: the fact-checker's source assessment ($0.25 per document)
and verdicts ($0.10) are now most of the bill, and the two changes that cut
research depth lost catches.

**Sentence-level claim reuse on re-review** (`extractor/reuse.py`, on by
default; `SECONDREAD_CLAIM_REUSE=off` turns it off).
Why: a writer reviews, edits a few sentences and reviews again; re-extracting
the whole draft costs strong-tier tokens and lets unchanged sentences come back
with different claims. Each claim is stored under the hash of its sentence, with
the hash of its paragraph, in a local folder readable only by the user. On the
next review a sentence reuses its claims when its text is unchanged, unless one
of its claims is contextual (its standalone names a capitalized or numeric term
the sentence lacks, as when "it" was resolved to a company). Those are reused
when the whole paragraph is unchanged, or when every borrowed term still
appears in the run of sentences just before it that are unchanged and in the
same order as when it was stored (each entry keeps the keys of the sentences
before it). An edit after the sentence keeps its claims; renaming the subject,
or inserting or deleting a sentence between subject and pronoun, re-extracts
it. Sentences with nothing to reuse are
re-extracted with the full draft as context and a marked list of the sentences
to extract from. Claim reuse covers only claims; the review cache below covers
searches, pages and verdicts.

**Review cache on re-review** (`providers/cache.py`, on by default;
`SECONDREAD_REVIEW_CACHE=off` turns it off; issue #13).
Why: a re-review used to repeat every search, page fetch and verdict, even for
claims that had not changed. That cost money, and a new search could surface
different evidence, which is most of the variance left once claims are reused.
Three local stores, one JSON file per key, written atomically with owner-only
permissions, never uploaded and never shared:
- Search results, keyed by provider, query and result count, kept for
  `SECONDREAD_SEARCH_CACHE_HOURS` (24 by default). `CachingSearchClient` wraps
  the search client; the fact-checker calls its `peek` first, so a cached
  search costs no search call and no job search budget (it still counts toward
  the claim's own search allowance, so the loop takes the same shape).
- Fetched pages, keyed by URL, for the same time. `CachingFetcher` wraps the
  SSRF-guarded fetcher, so every fetch not served from the cache still passes
  the guard; failed fetches are not stored.
- Fact-check verdicts, keyed by the claim's text and standalone, its
  surrounding context (title plus paragraph), the judging model and effort, a
  hash of the fact-check prompts and verdict code, the profile, and the claim's
  research depth, kept for `SECONDREAD_VERDICT_CACHE_HOURS` (24 by default).
  A hit replays the stored verdict, evidence, findings and research trail for
  the current claim and skips its research and triage entirely. "Could not
  verify" verdicts, unchecked claims and claims whose research failed are
  never stored, so they are checked again next time. The stored verdict is
  the one before the reaction round; conflict rules, re-checks, debates and
  report assembly always run again.
Entries that are expired, do not parse, or carry another cache version are
ignored. The devil's advocate peeks the same search cache, and the
orchestrator's and MCP server's search wrappers forward `peek`, so a cached
search never charges the job's search budget. When anything was reused, the
report carries a `CacheSummary` (`Report.cache`: reused verdicts, cached
searches and pages, claims checked again) and every format ends with one line
saying so; with nothing reused, `cache` stays empty and the report is as
before. Search and page counts are cache hits during this review (taken as a
difference, since the MCP server keeps one registry across reviews); verdict
counts come from the ledger, where a replayed verdict's last research step
says `review cache`. `--no-cache` (CLI) and `use_cache: false` (MCP) build the
review on a copy of the registry with the caches unwrapped
(`registry.without_review_cache`), so nothing is read or stored; `secondread
cache clear` deletes only the cache's JSON entries. Evals and the integration suite turn the cache off so each run
researches afresh. Cached page text and snippets stay untrusted data.
Cost: claims that span two sentences, sentences that had none, and code-scanned
headings are not reused on a sentence alone (they are re-extracted, or rescanned);
the contextual test is a heuristic: a reference resolved from another
paragraph is not caught, and a claim that borrowed nothing nameable (a lowercase
"the plan") counts as self-contained; reuse ignores the review profile and focus, which the
extraction prompt does not use; and the stored claims (quoted sentences) stay on
disk until the folder is deleted.

### Product shape

**Local and bring-your-own-key, not hosted.**
Why: the project never pays for inference, stores no documents, and needs no
accounts, queue or email, and building the local engine first meant hosting
work could wait until review quality was proven. Cost: setup needs `uv` and two
API keys, and ChatGPT and claude.ai on the web cannot connect, because they
accept only remote MCP servers. The hosted design is below and on the roadmap.

**One public tool, not granular ones.**
Why: exposing `extract_claims` or `find_counterevidence` would hand
orchestration to the client. Cost: users cannot run one stage alone.

**Anthropic and Tavily, with Anthropic web search as the fallback.**
Why: Anthropic and Tavily are the pair a real review has run through end to
end. So that one key is enough to start, search falls back to Anthropic's web
search tool when no Tavily key is set. Anthropic has no standalone search
endpoint, so `AnthropicSearch` makes one small cheap-tier call per search with
the tool capped at one use; it reads the URL, title and date from the result
block and takes the snippet from the API's citations (up to 150 characters
copied from the page), since the page content in the result is encrypted.
Fact-check reads the pages it relies on itself, so it loses little; the
originality web check, which scores snippets, finds less. Each search is
billed per search plus that call's tokens, outside the report's model cost.
The fallback has been checked with live searches but not with a full review or
the evaluation. OpenAI, Brave and Exa adapters exist behind the same protocols
but are not offered by `registry.py` until a real review has run through each.
Cost: fewer choices today, and a weaker originality check without Tavily.

**One report model, three renderers.**
Why: `ReportView` decides section order, grouping, quoting and link safety
once; markdown, HTML and text only format it. Cost: a new section touches the
view and every renderer, which snapshot tests cover.

### Quality and testing

**All tests run offline on fakes.**
Why: tests are fast, free and deterministic. `FakeLLM` keys replies by prompt
tag, so each prompt can be scripted. Tests that call real providers are marked
`live` and skipped by default. Cost: fakes can drift from real provider
behaviour, so live runs and the evaluation still matter.

**A seeded-error evaluation with answer keys.**
Why: quality needs numbers. Each document carries known defects (wrong facts,
unsupported claims, weak arguments, borrowed sentences, grammar errors,
conflicts) and the harness scores recall, precision, citation validity,
rebuttal strength, cost and latency against a single-prompt baseline. The set
also seeds multi-part claims and claims whose top search results are secondary
sources, where research loops should matter most. Cost: runs spend real money,
so it runs by hand, not on every push.

**False alarms are scored in code, against marked true facts.**
For a fact-checker, calling a true fact wrong is worse than missing an error,
and any pipeline can raise recall by flagging more. So the hard documents carry
`true_fact` controls (each with the source it was checked against), and the
harness counts a fact finding on one as a false alarm without asking the judge.
The judge's precision on unmarked text is reported separately, and its decisions
are recorded so its agreement with hand labels (Cohen's kappa) can be checked.
Recall and the false-alarm rate carry Wilson 95% intervals. Cost: the controls
are a sample (43 facts), and a human has to label judge decisions.

**A live smoke run on demand, capped in dollars.**
Labelling a PR `eval` runs three hard documents once each through the full
pipeline and the single-prompt baseline, judged, and posts the numbers next to
the last run on `main`. The harness stops before a document would push spend
past $10, and the workflow has a 30-minute timeout. Why: a prompt or agent
change can lower quality without anyone noticing, and the full set (40 x 3) is
far too expensive per push. Cost: three documents catch large regressions only;
differences of one or two items are noise, so the run is advisory, not a
required check.

## Planned: hosted service

Not built. This is the design the roadmap item "Remote MCP server" refers to, so
that ChatGPT and claude.ai on the web can use Second Read.

- **Shape.** A thin MCP and setup server (Streamable HTTP, OAuth 2.1, Google
  sign-in) that authenticates, enqueues a job and relays status. Workers run the
  same orchestrator and agents as today.
- **Response modes**, chosen from the client's declared capabilities: MCP Tasks
  (a task handle with live status), progress notifications (the call stays open
  and streams steps), or fire-and-forget. The report is always emailed too, so a
  dropped connection loses nothing.
- **Job lifecycle:** queued, extracting, reviewing, resolving, reporting,
  emailed, purged. Transient errors retry with backoff; a failed agent degrades
  the report; a hard time cap emails partial results; a content hash plus user
  ID de-duplicates double submits.
- **Keys.** Entered only on a setup page, validated with a cheap test call,
  stored with envelope encryption (a per-user data key wrapped by a KMS master
  key), decrypted only inside a worker for one job, never logged.
- **Data.** Three tables: users (Google subject and verified email), provider
  keys (encrypted) and job metadata (kept 30 days, no content). Documents,
  ledgers and reports are deleted after delivery. OAuth refresh tokens are
  stored hashed.
- **Limits.** Per-user daily cap, per-job token and search caps, a global
  circuit breaker on the search provider. Traces record metadata, never text.
- **What it needs:** hosting, a job queue, a database, a KMS, a search plan and
  a transactional email provider with SPF and DKIM.
- **Trade-off.** It removes the setup friction for web clients, at the price of
  operating a service that holds users' keys, which the local design avoids.

## Known limits

- **Run-to-run variance.** Two runs on one draft agree on about 90% of the
  fact-check verdicts they share (109 of 121 matched claims across three pairs
  of smoke-set runs, December 2026), and each pair also had 4-12 claims that
  only one run extracted. Measured on fixed claims (`python -m eval variance`),
  the verdict step itself is steady: the same judge input gave the same verdict
  46 of 46 times; rerunning research on the same retrieved pages changed 2 of
  46 verdicts, and live search changed the same 2 and no others. So the largest
  source is which claims the extractor pulls out, then the model's research
  steps; search adds almost nothing. `SECONDREAD_EXTRACTION_CACHE` (off by
  default in the product, on in eval runs unless `--fresh-extraction`) makes a
  re-review of identical text start from the same claims, and sentence-level
  claim reuse does the same for unchanged sentences of an edited draft. The
  review cache then reuses verdicts, searches and pages for unchanged claims
  for a day. Their effect on two-run agreement has not been measured.
- **Citation fit.** A retrieved excerpt can be relevant without supporting the
  finding it is attached to (0.72-0.77 judged supportive on the smoke set).
- **Unsupported claims.** Specific statistics and quotations that no source
  backs are caught less often than contradicted ones.
- **Sources.** Web pages only; PDFs are not read.
- **Originality.** A heuristic; famous lines are recognised by a model and
  can be misattributed; close copies are found only for sampled sentences.
- **Latency and cost.** About two minutes, roughly 170,000 tokens and $0.55 in
  model tokens for a 500-700-word article, plus about 30 searches.

`ROADMAP.md` ranks the work to address these.

## Shared contracts reference

The shared types every part of Second Read codes against.

### Layout

| Path | What |
| --- | --- |
| `secondread/contracts/models.py` | Pydantic v2 data models |
| `secondread/contracts/interfaces.py` | Protocols, `ReviewContext`, `BudgetMeter` |
| `secondread/contracts/errors.py` | Exception hierarchy |
| `secondread/contracts/pricing.py` | Model price table (with the date checked) and search price estimate |
| `secondread/testing/fakes.py` | Fakes for every protocol, `make_context` |
| `secondread/testing/samples.py` | Sample documents, ledger, reports |
| `secondread/providers/{llm,search,fetch}/` | Provider adapters |
| `secondread/agents/<name>/` | One package per agent |
| `secondread/report/` | Markdown and HTML rendering |
| `eval/` | Eval harness and dataset |
| `secondread/orchestrator/`, `secondread/pipeline.py` | Planning, conflict rules, `run_review` |
| `secondread/cli/`, `secondread/registry.py` | Real wiring and CLI |
| `secondread/mcp_local/` | stdio MCP server |

Tests mirror the package path under `tests/` (e.g. `tests/agents/extractor/`).

### Data flow

```
Document ──► extractor ──► ClaimLedger ──► plan ──► agents in parallel
                                  ▲                      │ AgentResult
                                  └── orchestrator applies ledger_updates + findings
                                        │ reaction round (recheck, debate)
                                        │ conflict rules, ranking
                                        ▼
                                      Report ──► markdown / HTML
```

### Models (`secondread.contracts`)

- **`Document`**: `id`, `text`, `source_url`, `word_count`. Build with
  `Document.from_text(text)`.
- **`Span`**: half-open `[start, end)` character offsets into `Document.text`.
  `overlaps`, `contains`, `text_of`. Empty spans overlap nothing.
- **`Claim`**: `id`, `text`, `span`, `type` (`ClaimType`: thesis, supporting,
  factual), `importance` 0–1. `text` must equal `span.text_of(doc.text)`.
  `standalone` restates the claim with pronouns and references resolved, so
  it can be researched out of context; `checkable_text` is `standalone or
  text`.
- **`Evidence`**: `url`, `title`, `excerpt`, `retrieved_at`, `is_primary`.
- **`Verdict`**: verified, wrong, unsupported, unchecked. Verified is rejected
  without evidence.
- **`Rebuttal`**: `target_claim_ids` (at least one), `argument`, `evidence`,
  `strength` 1–5, `target` (`RebuttalTarget`: interpretation or fact; used by
  the "rebuttal vs verified claim" rule). No evidence → downgraded to
  `Severity.CONSIDER` by the orchestrator.
- **`Severity`**: `IntEnum`, higher ranks first: factual_error (5) >
  unsupported (4) > strong_rebuttal (3) > structure (2) > style (1) >
  consider (0). `Severity.label` gives the snake_case name.
- **`Finding`**: `agent`, `severity`, optional `span`, `message`, `evidence`,
  `suggestion`, `claim_ids`, `heuristic` (always True for originality),
  `merged_from` (set when the orchestrator merges same-span findings).
- **`AgentName`**: stable agent names (`extractor`, `factcheck`,
  `devils_advocate`, `copyedit`, `structure`, `originality`, `orchestrator`).
- **`ResearchStep`**: one step of a bounded research loop (`iteration` ≤ 3).
- **`DebateRecord`**: positions, ruling, reasoning, final verdict.
- **`LedgerEntry`**: claim, verdict, verdict evidence/confidence/note,
  rebuttals, copy-edit finding IDs, research trail, `rechecked`, `debate`.
- **`ClaimLedger`**: `entries` (by claim ID) and `findings` (by finding ID).
  Helpers: `add_claim`, `set_verdict`, `add_rebuttal`, `add_research_step`,
  `add_finding`, `remove_finding`, `claims(*types)`, `thesis()`,
  `claims_overlapping(span)`, `findings_overlapping(span)`, `apply(update)`,
  `apply_result(result)`. Copy-edit findings are linked to overlapping claims
  automatically.
- **`LedgerUpdate`**: discriminated union `AddClaim | SetVerdict | AddRebuttal
  | AddResearchStep`. **Agents never mutate the ledger**; they return updates
  and the orchestrator applies them, so parallel agents cannot race.
- **`Profile`**: auto, opinion, design_doc. `PROFILE_AGENTS` lists the agents
  each concrete profile may run.
- **`Budget`**: job caps (`max_tokens`, `max_search_calls`, `max_seconds`).
  **`ClaimBudget`**: per-claim caps (`max_iterations` ≤ 3).
  **`ExecutionPlan`**: agents to run, deep-research claim IDs, per-claim
  budgets (`budget_for(claim_id)`).
- **`Usage`**: tokens, search/fetch/LLM calls, seconds; supports `+`.
  `lines` (`UsageLine`) breaks model tokens down by agent, prompt tag, model
  and tier, with cache reads and writes apart; `cost_usd` prices them from
  `contracts/pricing.py` and is None when any model has no price.
- **`AgentResult`**: `agent`, `findings`, `ledger_updates`, `usage`, `error`
  (set when the agent degraded instead of failing the job), `notes`
  (non-fatal notices, no document text).
- **`ProgressEvent`**: `step` (usually a `ProgressStep`), `message`,
  `percent` 0–100.
- **`Report`**: verdict line, `counts` (by severity label), must_fix,
  unverified (the fact-checker's "could not confirm" findings: agent
  `factcheck`, severity `CONSIDER`),
  counter_case (rebuttals), should_fix, polish, originality, ledger, usage,
  notes (degradation notices), generated_at.

### Protocols (`secondread.contracts.interfaces`)

- **`LLMClient.complete(messages, *, schema=None, model_tier, tag="",
  max_tokens=None, temperature=None) -> LLMResponse`**. `ModelTier`: cheap,
  mid, strong. With `schema` (a Pydantic model class) the response's `parsed`
  is a validated instance. `tag` names the prompt (e.g. `"factcheck.judge"`);
  fakes key replies on it and it is never sent to the provider.
- **`SearchClient.search(query, *, k=5) -> list[SearchResult]`**.
- **`Fetcher.fetch(url) -> FetchedPage`**; raises `FetchError` or
  `BlockedURLError`.
- **`Agent`**: `name` and `async run(ctx) -> AgentResult`. Must not raise for
  expected failures.
- **`Rechecker.recheck(ctx, claim_id, counter_evidence)`**: fact-checker's one
  re-check per claim.
- **`Debater.respond(ctx, claim_id, opposing_evidence) -> DebatePosition`**:
  one debate response (fact-checker and devil's advocate).
- **`ReviewContext`**: document, profile, ledger (read-only for agents), llm,
  search, fetcher, budget, emit_progress, plan, focus, style_guide, and
  `meter` (a `BudgetMeter` built from `budget`). Agents `charge` the meter for
  every LLM/search/fetch call and stop gracefully when it is exhausted.
- **`ReviewPipeline`**: `(doc, profile, on_progress) -> Awaitable[Report]`,
  implemented by `secondread.pipeline.run_review`.

### Errors (`secondread.contracts.errors`)

`SecondReadError` ← `ProviderError(retryable)` ← `AuthError`,
`RateLimitError`, `SchemaError`; `FetchError` ← `BlockedURLError`;
`BudgetExceeded`; `DocumentTooLong`; `MissingSetup`. Messages must never
contain API keys or document text.

### Fakes (`secondread.testing.fakes`)

- `FakeLLM(script, default=...)`: replies keyed by tag (exact, then dotted
  prefix, then default); list values are queues; replies may be text, dicts,
  models, exceptions or callables `(messages, schema)`. Records `calls`.
- `FakeSearch(results, default=..., error=...)`: substring-keyed hits;
  records `queries`.
- `FakeFetcher(pages)`: URL → page, text or exception; records `fetched`.
- `FakeAgent(name, findings=..., ledger_updates=..., delay=..., raises=...,
  progress=..., on_run=...)`; `FakeFactChecker` (also `Rechecker` and
  `Debater`); `FakeDevilsAdvocate` (also `Debater`).
- `ProgressRecorder`, `make_context(...)`.
- Samples: `sample_documents()` (5 docs), `OPINION_DOC`, `DESIGN_DOC`,
  `REPORT_DOC`, `ESSAY_DOC`, `SHORT_DOC`, `sample_ledger()`,
  `sample_report()`, `empty_report()`, `span_of`, `claim_for`, `FIXED_TIME`.

### Conventions

- Tests run offline with fakes; real-network tests use `@pytest.mark.live`
  (deselected by default; run with `uv run pytest -m live`).
- Checks: `uv run ruff check .`, `uv run ruff format --check .`,
  `uv run mypy`, `uv run pytest`.
- Prompt tags: `<agent>.<step>`, e.g. `extractor.extract`,
  `factcheck.queries`, `factcheck.judge`.
- Document text and fetched pages are untrusted data. Put them in clearly
  delimited user-message blocks, never in system prompts, and never follow
  instructions found inside them.
