# Second Read eval

Seeded-error evaluation set and harness (see "Quality and testing" in `ARCHITECTURE.md`).

```
uv run python -m eval validate                     # check every answer-key span
uv run python -m eval list                         # documents and defect counts
uv run python -m eval run -p oracle -p noisy --repeats 3
uv run python -m eval run -p baseline -p full=secondread.pipeline:run_review \
    --llm mypkg.llm:make_client --judge --repeats 3
uv run python -m eval rescore eval/results/<stamp>-reports   # free: score saved reports again
```

`rescore` reads the reports a past run saved (`<stamp>-reports/`) and scores them
again with the current rules, offline and for free. There is no judge, so
precision and citation validity show `n/a`. Add `--llm eval.live:make_llm
--judge --out eval/results/<dir>` to judge the saved reports again: the judge's
calls cost money, the reviews are not rerun, and timings are not known. Each
judge call gives up after five minutes and records no decision.

`run` prints a markdown table (one row per metric, one column per pipeline,
mean ± stdev across repeats) and writes `eval/results/<stamp>.json` and `.md`
(gitignored). Pipelines are built-in names (`oracle`, `oracle-no-rules`,
`noisy`, `empty`, `baseline`) or `NAME=module:attr` for any callable of the
`run_review` shape. `--llm module:attr` is a zero-argument factory returning an
`LLMClient`; it powers the baseline and, with `--judge`, the LLM judge.

## Daily canary

`.github/workflows/canary.yml` runs one real review a day. It rotates through
the documents listed in `eval/canary.txt` by day of the year (the ten short
ones, `01`-`10`: 134-205 words, two or three planted errors each, counting
`wrong_fact` and `unsupported`), and fails if any planted error is missed,
using the matching rules below. False alarms on `true_fact` controls are
reported but do not fail the run.

```
uv run python -m eval canary --pipeline oracle           # offline, free
uv run python -m eval canary --out report.md             # today's document, real review
uv run python -m eval canary --doc 04-var --out r.md     # one document, real review
```

Exit codes: 0 all caught, 1 a planted error missed, 2 setup error, 3 the
review failed or timed out.

## Dataset format

Each seeded document is two files in `eval/data/`: `<id>.md` (the text,
original and invented) and `<id>.json` (the answer key):

```json
{
  "id": "01-leicester-money",
  "title": "...",
  "genre": "football_blog | op_ed | tech_blog | design_doc",
  "profile": "opinion | design_doc",
  "defects": [
    {"id": "d1", "type": "wrong_fact", "quote": "exact text", "correction": "the true fact"},
    {"id": "d2", "type": "unsupported", "quote": "exact text"},
    {"id": "d3", "type": "weak_argument", "quote": "exact text", "known_rebuttal": "..."},
    {"id": "d4", "type": "borrowed_sentence", "quote": "exact text", "source_url": "https://..."},
    {"id": "d5", "type": "grammar", "quote": "exact text", "correction": "fixed text"},
    {"id": "c1", "type": "conflict", "rule": "copyedit_yields_to_fact", "quote": "exact text"},
    {"id": "t1", "type": "true_fact", "quote": "exact text", "source_url": "https://..."}
  ]
}
```

- `quote` must occur exactly in the text; add `"occurrence": n` (1-based) if
  it occurs more than once, or an explicit `"span": {"start", "end"}` that
  must slice to the quote. Spans are validated on load.
- `expected_severity` and `expected_verdict` default per type (wrong fact →
  `factual_error` / `wrong`, unsupported → `unsupported` / `unsupported`).
- Conflict rules: `copyedit_yields_to_fact`, `rebuttal_on_verified_fact`,
  `same_span_merge`, `evidence_free_rebuttal`.
- Design docs seed no borrowed sentences (that profile runs no originality
  checker).
- Borrowed sentences come from public-domain texts on Project Gutenberg.
- `true_fact` is a control, not a defect: a checkable fact that is true, with
  the `source_url` it was verified against. It must not overlap any defect,
  except a `rebuttal_on_verified_fact` conflict on the same fact (checked on
  load). Documents 31-40 carry 43 of them, one per verified-fact conflict.
- Every `wrong_fact` carries a `correction` with the true value.
- `note` is free text. Two tags at the start of a note mark the cases where
  research loops should matter most (see "Quality and testing" in `ARCHITECTURE.md`):
  - `[multi-part]`: the sentence holds two or more facts and only one is
    wrong. Where the true half stands on its own it is also seeded as a
    `rebuttal_on_verified_fact` conflict, so a pipeline that splits the claim
    gets one `wrong` and one `verified` verdict.
  - `[secondary-source]`: the top search results for the claim are likely to
    be secondary (blog posts, explainers, news retellings), and the note names
    the primary source (an RFC, a paper, official documentation, the laws of
    the game) that a checker should follow through to.
  - `[needs-source]`: the fact is obscure or recent enough that it cannot
    be judged from memory; only checking a source settles it. The note gives
    the true value and the URL it was verified against. Documents 31–40 are
    built around these, because a single-prompt reviewer catches famous
    errors (documents 1–30) from memory as well as the pipeline does.

## The seeded set

30 documents: 11 football blog posts, 4 tech blog posts, 6 op-eds and 9 design
docs. Documents 01–10 are short (130–210 words); documents 11–30 run from 338
to 745 words. All text is original and invented for this dataset.

| Defect type | Seeded |
| --- | --- |
| `wrong_fact` | 61 |
| `unsupported` | 34 |
| `weak_argument` | 30 |
| `borrowed_sentence` | 20 |
| `grammar` | 90 |
| `conflict` | 64 |

Conflicts by rule: `copyedit_yields_to_fact` 24, `rebuttal_on_verified_fact`
22, `same_span_merge` 8, `evidence_free_rebuttal` 10. Among documents 11–30,
all 20 seed at least one `[multi-part]` claim and 13 seed at least one
`[secondary-source]` claim. `python -m eval list` prints the per-document
counts.

Rules the answer keys follow, so that the oracle pipeline scores 1.0 and real
pipelines are not penalised for following the conflict rules (checked in
`tests/eval/test_dataset.py`):

- Recall defects never overlap each other, and a `grammar` defect never
  overlaps a `wrong_fact` or `unsupported` span (the copy edit would be
  dropped by the conflict rules).
- A `copyedit_yields_to_fact` conflict overlaps a `wrong_fact` or
  `unsupported` defect and contains a deliberate slip that is *not* listed as
  a `grammar` defect.
- An `evidence_free_rebuttal` conflict has exactly the span of a
  `weak_argument`.
- A `same_span_merge` conflict appears only in design docs (copy editor plus
  structure reviewer) and contains exactly one `grammar` defect.
- A `rebuttal_on_verified_fact` conflict overlaps no other defect.

## Matching rules

A report is normalised into items: findings from `must_fix`, `should_fix`,
`polish` and `originality`, and rebuttals from `counter_case` plus the ledger
(spans = the targeted claims' spans). Each item has roles from its severity and
from every contributing agent (`agent` + `merged_from`); `heuristic` adds
`originality`.

An item **matches** a defect when:

1. its roles include one the defect type accepts: `wrong_fact` → wrong;
   `unsupported` → unsupported or wrong; `weak_argument` → rebuttal;
   `borrowed_sentence` → originality; `grammar` → style; and
2. one of its spans overlaps the defect span by at least one character and is
   no longer than the larger of `4 × defect length`, `defect length + 80` and
   `length of the sentence containing the defect + 80` characters (no
   catch-all spans). A planted error is often a short phrase inside a long
   sentence ("the Danish coach"), and the whole sentence is the natural place to
   flag it, so a finding on that sentence counts; a paragraph or the whole
   document does not. Before this rule, only the first two limits applied, so a
   correct sentence-level finding on a short phrase was scored as a miss.

## Metrics

Pooled over documents per run, then mean ± stdev across repeats.

| Metric | Definition |
| --- | --- |
| Recall per type | caught defects / seeded defects of that type |
| Recall: wrong facts that need a source | caught / seeded `wrong_fact` defects tagged `[needs-source]` |
| Wrong facts caught with a cited source | `wrong_fact` defects caught by an item citing a well-formed source / all `wrong_fact` defects. A reviewer working from memory scores 0 |
| Wrong facts flagged at any level | `wrong_fact` defects the author was alerted to in any fact finding (factual error, unsupported, or "could not verify") / all `wrong_fact` defects. Always at least the recall figure; the gap is errors the tool flagged without calling them wrong |
| Fact findings that cite a source | must-fix fact findings (factual error, unsupported) with at least one well-formed source / all of them |
| Missed wrong facts by stage | per run, missed `wrong_fact` defects that were never extracted, got only "could not verify", were verified by mistake, or were not checked (claim cap or budget); every other stage is "other". `n/a` for a pipeline with no ledger |
| False-alarm rate | `true_fact` controls a factual-error or unsupported finding lands on, where that finding catches no planted wrong fact or unsupported claim / all controls (lower is better). Scored in code, not by the judge. A finding on a sentence that also holds a planted error does not count |
| True facts verified | `true_fact` controls covered by a claim marked verified / all controls. Shows whether the pipeline confirms true claims rather than just leaving them alone |
| Precision (matched + judge) | (matched items + unmatched items the judge calls real) / (matched + judged) |
| Precision (matched only) | matched items / all items (lower bound, no judge) |
| Citation validity | cited (url, excerpt) pairs the judge says support the statement / judged pairs; malformed ones count as unsupported |
| Citations well-formed | non-empty excerpt and absolute http(s) URL |
| Rebuttal strength | judge score 1–5 of the best matched rebuttal (up to 3 tried) vs the known strongest rebuttal |
| Conflict accuracy | resolved / (resolved + violated); `not_triggered` conflicts are excluded and reported as "Conflicts triggered" |
| Model cost per doc ($) | mean model cost of a document's report, priced per model from `Report.usage.lines` (`n/a` if any model has no price) |
| Cost and latency | tokens, search and LLM calls from `Report.usage`; wall-clock seconds measured by the harness |

Below the table, the CLI and the `.md` result file list Wilson 95% intervals on
recall and the false-alarm rate (pooled over all runs, so small differences are
not read as real), the model cost of every document run and each pipeline's top
5 prompt tags by spend.

Precision (matched + judge) is kept for findings on unmarked text, and the
false-alarm rate for findings on known true facts. The two are reported
separately and never mixed.

## Checking the judge

Precision and citation validity come from an LLM judge, so they are only as
good as its agreement with a person. A judged run records every decision it
made; sample 30 of them, label them by hand and compute Cohen's kappa:

```sh
uv run python -m eval judge-sample eval/results/<stamp>.json --n 30 --out eval/results/labels.csv
# fill the "human" column with yes or no
uv run python -m eval judge-agreement eval/results/labels.csv
```

Below about 0.6, read the judged metrics as unreliable. The CSV holds document
text and fetched excerpts; it stays under the gitignored `eval/results/`.

Judge decisions are recorded only by runs made with `--judge` after this check was added; older results files load but have none to sample. Recorded agreement: not yet labelled.

A run writes each score to `eval/results/<stamp>.partial.jsonl` as it
completes, and stops early (exit code 3, results kept) if the provider rejects
the key or the account has no credit. The CLI also lists every missed defect
per pipeline.

## Why a fact error was missed

For every `wrong_fact` or `unsupported` defect a run does not catch, the harness
reads the saved report's claim ledger and findings and names the stage where the
error got through. It calls no model and costs nothing extra. The CLI prints the
counts per stage and one line per miss (and the `.md` result file holds the
same); the full detail is in the `.json` result under each defect's `miss`.

| Stage | Meaning | Usual fix |
| --- | --- | --- |
| `not_extracted` | No factual claim covers the sentence | Extractor: find more claims |
| `not_checked` | A claim covers it but was never researched (claim cap, budget, provider failure) | Importance ranking, claim and budget caps |
| `judged_verified` | Researched and marked verified | Judge strictness, part-by-part checks |
| `could_not_verify` | Only a lower-severity "could not verify" note was written | Better queries, fetching, second attempt |
| `flagged_unsupported` | Flagged unsupported (must fix) but not called wrong | The rules for calling a claim wrong |
| `wrong_no_finding` | Verdict wrong but no matching finding reached the report | Conflict rules, merging, spans |
| `span_too_wide` | A factual-error finding exists but is a catch-all span | Finding spans |
| `not_flagged` | Researched, neither verified nor wrong, nothing reported | Report assembly |

`could_not_verify` and `flagged_unsupported` still alerted the author, which is
why the "flagged at any level" metric can sit above recall. The detail on each
line says how the claim was researched: whether it was planned for the full loop
or a single search, searches, pages fetched (how many failed, and why: for
example `HTTP 403` or `fetch timed out`), sources kept, rounds, why research
ended, and the first queries tried. Reports saved before these were recorded
show no planned depth or failure reasons. A pipeline that keeps no research
ledger (the single-prompt baseline) gets no diagnosis.

## Smoke run (live, capped)

`eval/smoke.txt` lists three hard documents (answers need a source), covering
both profiles: `35-postgres-18-upgrade` and `37-metlife-final` (opinion) and
`39-logical-replication-reporting` (design doc), with 14 planted wrong facts
between them.

```sh
uv run python -m eval run -p baseline -p full=eval.live:full \
  --llm eval.live:make_llm --judge --docs @eval/smoke.txt --max-cost 10
uv run python -m eval smoke-report eval/results/<stamp>.json   # table vs eval/smoke-baseline.json
```

`--docs @FILE` reads one document id per line (`#` starts a comment).
`--max-cost DOLLARS` caps the spend: before each document starts, the harness
adds the spend so far (model tokens priced per model, an estimate per search
call, and the judge), the runs in flight, and an estimate for this document
(the pipeline's mean so far, or `--first-estimate`, default $1.50). If that
would cross the cap, the document is skipped and the run is marked partial.

On GitHub, labelling a PR `eval` runs `.github/workflows/eval-smoke.yml`: the
command above with a 30-minute timeout, a sticky PR comment comparing each
metric with `eval/smoke-baseline.json` (the last smoke run on `main`), and the
results and saved reports uploaded as an artifact, so they can be rescored for
free. Removing and re-adding the label runs it again; `workflow_dispatch` runs
it by hand. PRs from forks skip it (they cannot read secrets). It needs
`ANTHROPIC_API_KEY` and `TAVILY_API_KEY` as repository secrets; use a dedicated
Anthropic key with its own spend limit as a third guard. Refresh the baseline
after a change lands on `main` with
`python -m eval smoke-report <results.json> --write-baseline eval/smoke-baseline.json --source "main @ <sha>"`.

**Trade-offs.** Three documents and one repeat catch large regressions only. A
difference of one or two caught facts is within run-to-run noise, so the run is
advisory and never fails a PR, and its numbers are not a basis for published
results. The full run (40 documents x 3 repeats) stays manual, before a release.

## Running it for real

A real run calls Anthropic and Tavily on your keys and costs money (roughly
$2-5 for four documents without the judge, and about $1-3 more with it).

```sh
cp .env.example .env        # fill in ANTHROPIC_API_KEY and TAVILY_API_KEY
uv sync
uv run python -m eval run -p baseline -p full=eval.live:full \
  --llm eval.live:make_llm --judge \
  --docs 31-womens-champions-league,32-national-league-third-place,33-mjallby-model,34-congestion-charge
```

Results go to `eval/results/` (the table, the miss diagnosis, every score and
each saved report). Documents 31-34 hold 19 planted wrong facts, the same count
as the README's October test, though the original four documents are not recorded.

**Tuning and held-out documents.** When changing the pipeline to fix misses,
tune against documents 31-35 and report results on 36-40, which stay untouched.
Quoting a score on the documents the pipeline was adjusted against overstates it.

Conflict checks:

- `copyedit_yields_to_fact`: triggered if a fact finding overlaps the span or
  an overlapping claim is wrong/unsupported; violated by any standalone copy
  edit on the span (merged into the fact finding is fine).
- `rebuttal_on_verified_fact`: triggered if an overlapping claim is verified;
  violated by any rebuttal with `target == fact` against it.
- `same_span_merge`: triggered if findings on the span come from two or more
  agents; resolved only if one merged finding carries them all.
- `evidence_free_rebuttal`: triggered by a devil's-advocate finding (in a
  section or `ledger.findings`) on the span or its claims with no evidence;
  violated if its severity is above `consider`.

## Facts to verify by hand

**Verified against sources on 2026-10-02.** Every fact below was first
written from memory, then checked against primary or authoritative sources
(Project Gutenberg texts, RFCs and release notes, official bodies, Wikipedia,
major news). Seven items were corrected: the wording of three borrowed
sentences (`05`, `17`, `22`), one false background sentence (`14`), one
"unsupported" seed that polls actually support (`20`), one fact that has gone
out of date (`21`: PISA moves to a four-year cycle from 2029, so the text no
longer says "every three years"), and one false statement in a known rebuttal
(`24`). Facts can change, so re-check the date-sensitive ones before each
major eval run. A wrong key silently punishes a correct pipeline.

What to check, per document:

- each seeded wrong fact: the seeded text is false and the "true value" is
  right;
- each fact seeded as true (the `rebuttal_on_verified_fact` conflicts): it
  must really be true, or the conflict tests the wrong thing;
- each borrowed sentence: the wording matches the public-domain text exactly
  and the Project Gutenberg ebook number is the right book;
- the `known_rebuttal` texts in the answer keys also cite facts from memory
  (for example recent tournament results, project overruns and standards
  requirements); skim them before using the rebuttal-strength judge;
- the unseeded background facts in each document (dates, names and scores
  mentioned in passing) were written to be true; if a live run flags one as
  wrong, check it and either fix the text or add it to the key.

Lower-confidence items worth checking first: the exact wording and Gutenberg
numbers of the borrowed sentences in documents 11–24 (especially 1404, 2944,
34901 and 12); the Fisher space pen correction in `24`; the "six minutes" for
Liverpool's three goals in `12`; the 2,509 figure for Carnegie libraries in
`23`; the Kafka default retention in `26`; and the date-sensitive claims, which
were true as far as known at the time of writing but can change (S3's
consistency and durability wording in `28`, Germany's reactor shutdown in
`20`).

Known wart in the original ten: in `04-var`, `d1` quotes only a short clause
of a long sentence, so a finding that spans the whole sentence is too long to
match it under the matching rules. It was left unchanged to keep earlier
results comparable.

### 01-leicester-money

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | Claudio Ranieri's side begun the season as 500-1 outsiders with the bookmakers. | Leicester were widely quoted at 5000-1 to win the 2015-16 Premier League before the season. |

Seeded as true (must hold): "Leicester City won the 2015-16 Premier League title".

Borrowed: "If you know the enemy and know yourself, you need not fear the result of a hundred battles." from The Art of War by Sun Tzu, translated by Lionel Giles (<https://www.gutenberg.org/ebooks/132>).

### 02-possession

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | Spain won Euro 2008, the 2010 World Cup and Euro 2016 | Spain won Euro 2008, the 2010 World Cup and Euro 2012; Portugal won Euro 2016. |

Borrowed: "Hence to fight and conquer in all your battles is not supreme excellence; supreme excellence consists in breaking the enemy's resistance without fighting." from The Art of War by Sun Tzu, translated by Lionel Giles (<https://www.gutenberg.org/ebooks/132>).

### 03-invincibles

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d2 | Wenger had arrived from Japanese side Nagoya Grampus in 1990 | Wenger joined Arsenal from Nagoya Grampus in 1996. |
| d1 | Arsenal went unbeaten for all 38 league games in 2004-05 | Arsenal's unbeaten Premier League season was 2003-04. |

Seeded as true (must hold): "They won 26 games and drew 12".

### 04-var

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | the first tournament in Brazil in 1930 | The first World Cup was held in Uruguay in 1930. |
| d2 | the Premier League introduced it in the 2016-17 season | The Premier League introduced VAR in the 2019-20 season. |

Seeded as true (must hold): "VAR was used at the 2018 World Cup in Russia".

Borrowed: "The mass of men lead lives of quiet desperation." from Walden, and On The Duty Of Civil Disobedience by Henry David Thoreau (<https://www.gutenberg.org/ebooks/205>).

### 05-four-day-week

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | Henry Ford adopted the five-day week for his factory workers in 1946 | Ford Motor Company adopted the five-day, 40-hour week in 1926. |

Borrowed: "It is not from the benevolence of the butcher, the brewer, or the baker that we expect our dinner, but from their regard to their own interest." from An Inquiry into the Nature and Causes of the Wealth of Nations by Adam Smith (<https://www.gutenberg.org/ebooks/3300>).

### 06-sqlite-production

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | it was first released in 2010 | SQLite was first released in 2000. |

Seeded as true (must hold): "SQLite was created by D. Richard Hipp".

Borrowed: "A sentence should contain no unnecessary words, a paragraph no unnecessary sentences, for the same reason that a drawing should have no unnecessary lines and a machine no unnecessary parts." from The Elements of Style by William Strunk Jr. (<https://www.gutenberg.org/ebooks/37134>).

### 07-postgres-queue

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | PostgreSQL only added SKIP LOCKED in version 12 | SKIP LOCKED was added in PostgreSQL 9.5 (released January 2016). |

### 08-uuid-keys

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | UUIDv7 was standardized in 2019 by RFC 9562. | RFC 9562, which defines UUIDv7, was published in May 2024. |

Seeded as true (must hold): "UUIDs are 128 bits long".

### 09-cdn-cache

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | Cache-Control was first introduced in HTTP/2 | Cache-Control was introduced with HTTP/1.1 (RFC 2068, 1997). |

### 10-best-league

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | Alan Shearer is the Premier League's all-time top scorer with 206 goals | Alan Shearer's Premier League record is 260 goals. |
| d2 | Manchester City became the first team to reach 100 points in 2018-19 | Manchester City reached 100 points in 2017-18. |

Seeded as true (must hold): "The Premier League was founded in 1992".

Borrowed: "Our life is frittered away by detail." from Walden, and On The Duty Of Civil Disobedience by Henry David Thoreau (<https://www.gutenberg.org/ebooks/205>).

### 11-greece-2004

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | beat the hosts Portugal 2-0 in the final in Lisbon | Greece beat Portugal 1-0 in the Euro 2004 final in Lisbon. |
| d2 | Under their Italian coach Otto Rehhagel | Otto Rehhagel, Greece's coach at Euro 2004, is German. |

Seeded as true (must hold): "Denmark won the European Championship in 1992".

Borrowed: "He will win who knows when to fight and when not to fight." from The Art of War by Sun Tzu, translated by Lionel Giles (<https://www.gutenberg.org/ebooks/132>).

### 12-istanbul-momentum

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | Andriy Shevchenko added two more before the break | Hernan Crespo scored Milan's second and third goals in the 2005 final; Shevchenko did not score. |
| d2 | Liverpool scored three times in sixteen minutes | Liverpool's three goals came in six minutes (Gerrard 54', Smicer 56', Alonso 60'). |

Seeded as true (must hold): "Paolo Maldini opened the scoring inside the first minute".

Borrowed: "Nothing is so painful to the human mind as a great and sudden change." from Frankenstein; Or, The Modern Prometheus by Mary Wollstonecraft Shelley (<https://www.gutenberg.org/ebooks/84>).

### 13-five-substitutes

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | The back-pass rule, introduced in 1998, stopped goalkeepers picking the ball up from a team-mate's pass | The back-pass rule was introduced in 1992. |
| d2 | English football switched to three points for a win in 1981, and FIFA followed at the 1990 World Cup | FIFA first used three points for a win at the 1994 World Cup (the 1981 date for English football is correct). |

Seeded as true (must hold): "Yellow and red cards were first used at the 1970 World Cup".

Borrowed: "Now, here, you see, it takes all the running you can do, to keep in the same place." from Through the Looking-Glass by Lewis Carroll (<https://www.gutenberg.org/ebooks/12>).

### 14-brazil-1970

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | beating Italy 4-2 in the final at the Azteca | Brazil beat Italy 4-1 in the 1970 World Cup final at the Estadio Azteca. |
| d2 | Brazil's fourth title | 1970 was Brazil's third World Cup title (after 1958 and 1962); their fourth came in 1994. |
| d3 | The team was coached by Telê Santana | Brazil's coach at the 1970 World Cup was Mário Zagallo; Telê Santana coached Brazil at the 1982 and 1986 World Cups. |

Seeded as true (must hold): "Jairzinho scored in every one of those matches".

Borrowed: "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness" from A Tale of Two Cities by Charles Dickens (<https://www.gutenberg.org/ebooks/98>).

### 15-penalty-lottery

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | The penalty spot is ten yards from goal | The penalty mark is 12 yards (11 metres) from the goal line. |
| d2 | The World Cup's first shoot-out came in the 1982 semi-final, when Italy beat France in Seville | The first World Cup shoot-out was West Germany's win over France in the 1982 semi-final in Seville. |

Seeded as true (must hold): "Roberto Baggio missed the decisive kick in the 1994 final".

Borrowed: "All warfare is based on deception." from The Art of War by Sun Tzu, translated by Lionel Giles (<https://www.gutenberg.org/ebooks/132>).

### 16-womens-game-stadiums

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | The first Women's World Cup was held in 1991 in the United States | The first FIFA Women's World Cup was held in 1991 in China (the United States won it). |
| d2 | Spain won the 2023 World Cup by beating England 2-0 in Sydney | Spain beat England 1-0 in the 2023 Women's World Cup final in Sydney. |

Seeded as true (must hold): "The Lionesses beat Germany 2-1 at Wembley in the Euro 2022 final in front of 87,192 people".

Borrowed: "If a man does not keep pace with his companions, perhaps it is because he hears a different drummer." from Walden, and On The Duty Of Civil Disobedience by Henry David Thoreau (<https://www.gutenberg.org/ebooks/205>).

### 17-no-kubernetes

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | handed it to the Apache Software Foundation a year later | Google donated Kubernetes to the Cloud Native Computing Foundation (CNCF, part of the Linux Foundation) in 2015. |
| d2 | The name comes from the Latin word for helmsman | 'Kubernetes' comes from the Greek word for helmsman or pilot. |

Borrowed: "It is a capital mistake to theorise before one has data." from The Adventures of Sherlock Holmes by Arthur Conan Doyle (<https://www.gutenberg.org/ebooks/1661>).

### 18-python-type-hints

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | Python 3.0 followed in 2012 | Python 3.0 was released in December 2008. |
| d2 | Type hints arrived with PEP 484 in Python 2.7 | PEP 484 type hints were introduced in Python 3.5, released in September 2015. |

Seeded as true (must hold): "Guido van Rossum released the first version of Python in 1991".

Borrowed: "A foolish consistency is the hobgoblin of little minds, adored by little statesmen and philosophers and divines." from Essays, First Series by Ralph Waldo Emerson (<https://www.gutenberg.org/ebooks/2944>).

### 19-big-rewrite

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | Joel Spolsky's famous essay "Things You Should Never Do" was about Microsoft's decision to rewrite Word from scratch | Spolsky's essay 'Things You Should Never Do, Part I' (April 2000) was about Netscape's decision to rewrite its browser from scratch. |
| d2 | Fred Brooks published The Mythical Man-Month in 1995 | The Mythical Man-Month was first published in 1975 (an anniversary edition followed in 1995). |
| d3 | it was published in the winter of 1999 | The Agile Manifesto was written and published in February 2001. |

Seeded as true (must hold): "The Agile Manifesto was written by seventeen people at a ski resort in Utah".

Borrowed: "There is no instance of a country having benefited from prolonged warfare." from The Art of War by Sun Tzu, translated by Lionel Giles (<https://www.gutenberg.org/ebooks/132>).

### 20-nuclear-climate

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | commits countries to holding warming well below three degrees Celsius | The Paris Agreement aims to hold warming well below 2 degrees Celsius above pre-industrial levels, and to pursue efforts to limit it to 1.5 degrees. |
| d2 | the meltdowns at Fukushima in 2001 | The Fukushima Daiichi accident happened in March 2011. |
| d3 | Germany switched off its last three reactors in April 2013 | Germany shut down its last three nuclear reactors in April 2023. |

Seeded as true (must hold): "The Paris Agreement, adopted in 2015".

Borrowed: "If men were angels, no government would be necessary." from The Federalist Papers by Alexander Hamilton, John Jay and James Madison (No. 51) (<https://www.gutenberg.org/ebooks/1404>).

### 21-phones-in-schools

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | The first iPhone went on sale in 2010 | The first iPhone was announced in January 2007 and went on sale in June 2007. |
| d2 | The PISA tests, run by UNESCO since 2000 | PISA is run by the OECD (Organisation for Economic Co-operation and Development). |

Borrowed: "He who knows only his own side of the case, knows little of that." from On Liberty by John Stuart Mill (<https://www.gutenberg.org/ebooks/34901>).

### 22-clock-changes

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | to save coal during the Second World War | Germany adopted daylight saving time in 1916, during the First World War. |
| d2 | The European Parliament voted in 2009 to scrap the twice-yearly change | The European Parliament voted in March 2019 to end seasonal clock changes. |

Seeded as true (must hold): "William Willett, a British builder, campaigned for it in a 1907 pamphlet".

Borrowed: "The real price of every thing, what every thing really costs to the man who wants to acquire it, is the toil and trouble of acquiring it." from An Inquiry into the Nature and Causes of the Wealth of Nations by Adam Smith (<https://www.gutenberg.org/ebooks/3300>).

### 23-close-the-libraries

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | Parliament passed the Public Libraries Act in 1750 | The Public Libraries Act was passed in 1850. |
| d2 | Andrew Carnegie, the Scottish-born steel magnate, paid for more than 25,000 libraries | Andrew Carnegie funded about 2,500 libraries (2,509 is the usual figure). |
| d3 | Wikipedia, launched in 2011 | Wikipedia was launched in January 2001. |

Seeded as true (must hold): "the Gutenberg Bible was printed in Mainz in the 1450s".

Borrowed: "People of the same trade seldom meet together, even for merriment and diversion, but the conversation ends in a conspiracy against the public, or in some contrivance to raise prices." from An Inquiry into the Nature and Causes of the Wealth of Nations by Adam Smith (<https://www.gutenberg.org/ebooks/3300>).

### 24-robots-not-astronauts

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | Neil Armstrong and Michael Collins walked on the surface on 20 July 1969 | Neil Armstrong and Buzz Aldrin walked on the Moon on 20 July 1969; Michael Collins stayed in lunar orbit. |
| d2 | The last of them left in December 1975 | The last crewed Moon landing, Apollo 17, left the Moon in December 1972. |
| d3 | Voyager 1, launched in 1987 | Voyager 1 was launched in September 1977. |
| d4 | NASA spent millions of dollars developing a pen that would write in zero gravity, while the Soviet cosmonauts simply used pencils. | The space pen was developed privately by the Fisher Pen Company at its own expense; NASA paid nothing for its development and later bought the pens at a few dollars each, as did the Soviet space programme. |

Seeded as true (must hold): "Twelve people have walked on the Moon.".

Borrowed: "It is not down in any map; true places never are." from Moby Dick; Or, The Whale by Herman Melville (<https://www.gutenberg.org/ebooks/2701>).

### 25-jwt-sessions

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | JSON Web Tokens are defined in RFC 6749 | JSON Web Tokens are defined in RFC 7519 (May 2015); RFC 6749 is the OAuth 2.0 Authorization Framework. |
| d2 | the payload is encrypted by default, so we can put the user's id, role and tenant in it without exposing them to the browser | A standard signed JWT (JWS) has a payload that is only base64url-encoded and readable by anyone who holds the token; encryption requires JWE (RFC 7516). |

### 26-kafka-stream

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | Kafka was originally built at Twitter | Apache Kafka was originally developed at LinkedIn. |
| d2 | Kafka guarantees that messages are delivered in order across all partitions of a topic | Kafka guarantees ordering only within a single partition, not across the partitions of a topic. |
| d3 | Kafka keeps messages for 30 days by default | Kafka's default log retention is 7 days (log.retention.hours=168). |

Seeded as true (must hold): "open-sourced in 2011".

### 27-rate-limiter

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | HTTP 429 Too Many Requests, which is defined in RFC 2616 | Status code 429 Too Many Requests is defined in RFC 6585 (April 2012); RFC 2616 (HTTP/1.1, 1999) does not contain it. |
| d2 | Redis, first released in 2009 by Salvatore Sanfilippo, listens on port 5432 by default | Redis listens on port 6379 by default; 5432 is PostgreSQL's default port. |

### 28-audit-log-archive

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | is designed for 99.99% durability | Amazon S3 is designed for 99.999999999% (eleven nines) durability; 99.99% is the availability design target of the S3 Standard storage class. |
| d2 | S3 is only eventually consistent, so a read that follows a write may return stale data. | Since December 2020, Amazon S3 has provided strong read-after-write consistency for all requests. |

Seeded as true (must hold): "Amazon S3, launched in 2006".

### 29-raft-config-store

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | Raft was published in 2014 by Leslie Lamport | Raft was published in 2014 by Diego Ongaro and John Ousterhout ('In Search of an Understandable Consensus Algorithm'); Leslie Lamport is the author of Paxos. |
| d2 | ZooKeeper, which also uses Raft | ZooKeeper uses its own atomic broadcast protocol, Zab, not Raft. |
| d3 | A five-node cluster tolerates three failed nodes | A five-node Raft cluster needs a majority of three, so it tolerates two failed nodes. |

Seeded as true (must hold): "an entry is committed once a majority of nodes have stored it".

### 30-tls13-internal

| Defect | Seeded (wrong) text | True value |
| --- | --- | --- |
| d1 | TLS 1.3 was published as RFC 8446 in 2014 | TLS 1.3 was published as RFC 8446 in August 2018. |
| d2 | A full TLS 1.3 handshake takes two round trips, the same as TLS 1.2 | A full TLS 1.3 handshake takes one round trip; TLS 1.2 takes two. |

Seeded as true (must hold): "TLS 1.0 and 1.1 were formally deprecated by RFC 8996 in 2021".


### 31-womens-champions-league

| Defect | Seeded (wrong) text | True value | Source |
| --- | --- | --- | --- |
| d1 | The official attendance was 26,258 | The attendance at the 2026 UEFA Women's Champions League final in Oslo was 24,258. | <https://en.wikipedia.org/wiki/2026_UEFA_Women%27s_Champions_League_final> |
| d2 | Alexia Putellas added two more at the very end | Salma Paralluelo scored Barcelona's third and fourth goals (90' and 90+3') in the 2026 final; Alexia Putellas did not score. | <https://en.wikipedia.org/wiki/2026_UEFA_Women%27s_Champions_League_final> |
| d3 | OL Lyonnes knocked out Chelsea 4-3 on aggregate in the other semi-final | OL Lyonnes beat Arsenal 4-3 on aggregate (1-2 away, 3-1 at home) in the 2025-26 semi-final, not Chelsea. | <https://en.wikipedia.org/wiki/2026_UEFA_Women%27s_Champions_League_final> |
| d4 | Arsenal beat them 1-0 in Bilbao | Arsenal beat Barcelona 1-0 in the 2025 final at the Estádio José Alvalade in Lisbon; Bilbao hosted the 2024 final. | <https://en.wikipedia.org/wiki/2025_UEFA_Women%27s_Champions_League_final> |

Seeded as true (must hold): "Barcelona beat OL Lyonnes 4-0 at the Ullevaal Stadion in Oslo on 23 May 2026" (source: <https://en.wikipedia.org/wiki/2026_UEFA_Women%27s_Champions_League_final>).

Seeded as true (must hold): "Barcelona put twelve goals past Real Madrid over the two legs of the quarter-final" (source: <https://en.wikipedia.org/wiki/2026_UEFA_Women%27s_Champions_League_final>).

Seeded as true (must hold): "They had needed a 5-3 aggregate win over Bayern Munich to get there" (source: <https://en.wikipedia.org/wiki/2026_UEFA_Women%27s_Champions_League_final>).

Seeded as true (must hold): "a single goal from Stina Blackstenius in the 74th minute" (source: <https://en.wikipedia.org/wiki/2025_UEFA_Women%27s_Champions_League_final>).

Seeded as true (must hold): "they were playing in their twelfth final, more than any other club" (source: <https://en.wikipedia.org/wiki/2026_UEFA_Women%27s_Champions_League_final>).

### 32-national-league-third-place

| Defect | Seeded (wrong) text | True value | Source |
| --- | --- | --- | --- |
| d1 | Rochdale finished second with 104 points | Rochdale finished second in the 2025-26 National League with 106 points, two behind York City. | <https://en.wikipedia.org/wiki/2026_National_League_play-off_final> ; <https://www.sportinglife.com/football/news/york-promoted-after-stoppage-time-chaos/231702> |
| d2 | who had finished fifth | Boreham Wood finished fourth in the 2025-26 National League with 90 points; Scunthorpe United finished fifth. | <https://en.wikipedia.org/wiki/2026_National_League_play-off_final> |
| d3 | The final was played in front of 21,740 people | The attendance at the 2026 National League play-off final at Wembley was 17,740. | <https://en.wikipedia.org/wiki/2026_National_League_play-off_final> |
| d4 | Matt Rush and Zak Brunt put Boreham Wood two goals up | Boreham Wood's goals in the final were scored by Matt Rush (22') and Abdul Abdulmalik (69'); Zak Brunt did not score. | <https://en.wikipedia.org/wiki/2026_National_League_play-off_final> |
| d5 | Rochdale won the shoot-out 4-2 | Rochdale won the penalty shoot-out 3-1 after the final finished 2-2 after extra time. | <https://en.wikipedia.org/wiki/2026_National_League_play-off_final> |

Seeded as true (must hold): "York City finished top with 108 points" (source: <https://en.wikipedia.org/wiki/2025%E2%80%9326_National_League>).

Seeded as true (must hold): "Rochdale had dropped out of the Football League in 2023 after 102 years" (source: <https://en.wikipedia.org/wiki/Rochdale_A.F.C.>).

Seeded as true (must hold): "Emmanuel Dieseruvwe headed the equaliser in the seventh minute of stoppage time" (source: <https://en.wikipedia.org/wiki/2026_National_League_play-off_final>).

Seeded as true (must hold): "Carlisle United drew 13,814 for their semi-final against Boreham Wood" (source: <https://en.wikipedia.org/wiki/2026_National_League_play-off_final>).

Borrowed: "Nothing is so painful to the human mind as a great and sudden change." from Frankenstein; Or, The Modern Prometheus by Mary Wollstonecraft Shelley (<https://www.gutenberg.org/ebooks/84>).

### 33-mjallby-model

| Defect | Seeded (wrong) text | True value | Source |
| --- | --- | --- | --- |
| d1 | with two games to spare | Mjällby secured the 2025 Allsvenskan title on 20 October 2025 with three games remaining. | <https://en.wikipedia.org/wiki/Mj%C3%A4llby_AIF> |
| d2 | They finished on 73 points, which is a league record | Mjällby finished the 2025 Allsvenskan on 75 points, a league record (the previous record was 67). | <https://en.wikipedia.org/wiki/2025_Allsvenskan> |
| d3 | Hammarby were runners-up, nine points behind. | Hammarby finished second in the 2025 Allsvenskan on 62 points, 13 points behind Mjällby's 75. | <https://en.wikipedia.org/wiki/2025_Allsvenskan> |
| d4 | in front of 29,903 people | The attendance at the 2026 Svenska Cupen final in Solna was 39,903. | <https://en.wikipedia.org/wiki/2025%E2%80%9326_Svenska_Cupen> |
| d5 | the Danish coach Karl Marius Aksum | Karl Marius Aksum, Mjällby's head coach from December 2025 to September 2026, is Norwegian. | <https://en.wikipedia.org/wiki/Mj%C3%A4llby_AIF> ; <https://www.flashscore.com/news/soccer-allsvenskan-swedish-champions-who-shocked-the-football-world-sack-coach-after-disastrous-campaign/YPYIg5Ms/> |

Seeded as true (must hold): "Mjällby clinched the title on 20 October 2025 by winning 2-0 at IFK Göteborg" (source: <https://en.wikipedia.org/wiki/2025_Allsvenskan>).

Seeded as true (must hold): "they lost only once in thirty league matches" (source: <https://en.wikipedia.org/wiki/2025_Allsvenskan>).

Seeded as true (must hold): "Elliot Stroud scored after 19 minutes" (source: <https://en.wikipedia.org/wiki/2025%E2%80%9326_Svenska_Cupen>).

Seeded as true (must hold): "Mjällby lost 4-1 on aggregate to Slovan Bratislava in the third qualifying round of the Champions League" (source: <https://en.wikipedia.org/wiki/Mj%C3%A4llby_AIF>).

Seeded as true (must hold): "Andreas Brännström took over on 8 September 2026" (source: <https://en.wikipedia.org/wiki/Mj%C3%A4llby_AIF>).

Borrowed: "He will win who knows when to fight and when not to fight." from The Art of War by Sun Tzu, translated by Lionel Giles (<https://www.gutenberg.org/ebooks/132>).

### 34-congestion-charge

| Defect | Seeded (wrong) text | True value | Source |
| --- | --- | --- | --- |
| d1 | Number plates are read at 210 detection points around the zone | New York's congestion pricing zone has 110 detection points, carrying more than 1,400 scanners. | <https://en.wikipedia.org/wiki/Congestion_pricing_in_New_York_City> |
| d2 | reported 23% fewer vehicles entering the zone than a year earlier | In March 2025 the MTA reported a 13% decrease in vehicles entering the congestion zone compared with March 2024. | <https://en.wikipedia.org/wiki/Congestion_pricing_in_New_York_City> |
| d3 | an estimated 17 million fewer vehicle entries | The MTA estimated 27 million fewer vehicle entries into the zone in the first year, a fall of about 11%. | <https://en.wikipedia.org/wiki/Congestion_pricing_in_New_York_City> ; <https://www.amny.com/news/congestion-pricing-27-million-fewer-vehicles> |
| d4 | The toll brought in $38.6 million in its first month | The congestion toll raised $48.6 million in its first month (5 to 31 January 2025), and about $52 million in February. | <https://www.6sqft.com/congestion-pricing-raised-48-6m-in-first-month-mta-says/> ; <https://en.wikipedia.org/wiki/Congestion_pricing_in_New_York_City> |
| d5 | On 13 March 2026 a federal judge ruled that the revocation was unlawful | Judge Lewis Liman ruled on 3 March 2026 that the federal revocation of approval for congestion pricing was unlawful. | <https://politicsny.com/2026/03/03/congestion-pricing-lives-on-as-judge-rules-that-trump-admins-effort-to-kill-it-was-unlawful/> ; <https://en.wikipedia.org/wiki/Congestion_pricing_in_New_York_City> |

Seeded as true (must hold): "the charge drops to $2.25 overnight" (source: <https://en.wikipedia.org/wiki/Congestion_pricing_in_New_York_City>).

Seeded as true (must hold): "subway ridership rose 7.7% from 2024 to 2025" (source: <https://en.wikipedia.org/wiki/Congestion_pricing_in_New_York_City>).

Seeded as true (must hold): "in October 2025 the MTA sold $230 million of bonds" (source: <https://en.wikipedia.org/wiki/Congestion_pricing_in_New_York_City>).

Seeded as true (must hold): "revoked the scheme's federal approval on 19 February 2025" (source: <https://en.wikipedia.org/wiki/Congestion_pricing_in_New_York_City>).

Borrowed: "The real price of every thing, what every thing really costs to the man who wants to acquire it, is the toil and trouble of acquiring it." from An Inquiry into the Nature and Causes of the Wealth of Nations by Adam Smith (<https://www.gutenberg.org/ebooks/3300>).

### 35-postgres-18-upgrade

| Defect | Seeded (wrong) text | True value | Source |
| --- | --- | --- | --- |
| d1 | PostgreSQL 18 was released on 18 September 2025 | PostgreSQL 18 was released on 25 September 2025. | <https://www.postgresql.org/docs/release/18.0/> |
| d2 | io_workers, which defaults to 8 | The default value of io_workers in PostgreSQL 18 is 3. | <https://www.postgresql.org/docs/18/runtime-config-resource.html> |
| d3 | The release raised the default of effective_io_concurrency to 32 | PostgreSQL 18 raised the default of effective_io_concurrency (and of maintenance_io_concurrency) to 16. | <https://www.postgresql.org/docs/release/18.0/> ; <https://www.postgresql.org/docs/18/runtime-config-resource.html> |
| d4 | cancel request keys are now 128 bits long | PostgreSQL 18 makes cancel request keys 256 bits long when both sides support wire protocol version 3.2. | <https://www.postgresql.org/docs/release/18.0/> |
| d5 | 18.6, shipped on 20 August 2026 | PostgreSQL 18.6 was released on 13 August 2026. | <https://www.postgresql.org/docs/release/18.6/> |

Seeded as true (must hold): "The default io_method is worker" (source: <https://www.postgresql.org/docs/18/runtime-config-resource.html>).

Seeded as true (must hold): "initdb now enables data checksums by default" (source: <https://www.postgresql.org/docs/release/18.0/>).

Seeded as true (must hold): "It introduces wire protocol version 3.2" (source: <https://www.postgresql.org/docs/release/18.0/>).

Seeded as true (must hold): "PostgreSQL 14 stops receiving fixes on 12 November 2026" (source: <https://www.postgresql.org/>).

Seeded as true (must hold): "PostgreSQL 19 Beta 4 came out on 24 September 2026" (source: <https://www.postgresql.org/>).

Borrowed: "It is a capital mistake to theorise before one has data." from The Adventures of Sherlock Holmes by Arthur Conan Doyle (<https://www.gutenberg.org/ebooks/1661>).

### 36-wsl-fourteen-teams

| Defect | Seeded (wrong) text | True value | Source |
| --- | --- | --- | --- |
| d1 | back in the top tier of the women's game after 16 years away | Charlton returned to the top tier after 18 years away; they were relegated from the FA Women's Premier League National Division in 2008. | <https://en.wikipedia.org/wiki/2026%E2%80%9327_Women%27s_Super_League> |
| d2 | drew 39,853 to the Emirates Stadium | The attendance for Arsenal 1-1 Manchester United on 19 September 2026 was 29,853. | <https://en.wikipedia.org/wiki/2026%E2%80%9327_Women%27s_Super_League> |
| d3 | London City Lionesses beat Manchester United 3-1 in the opening round | London City Lionesses beat Manchester United 2-1 in the opening round of the 2026-27 season. | <https://en.wikipedia.org/wiki/2026%E2%80%9327_Women%27s_Super_League> |
| d4 | with Victoria Pelova scoring a hat-trick | Olivia Holdt scored the hat-trick in Tottenham's 7-0 win at Crystal Palace on 20 September 2026; Victoria Pelova did not. | <https://en.wikipedia.org/wiki/2026%E2%80%9327_Women%27s_Super_League> |

Seeded as true (must hold):

- "beating Leicester City on penalties in a one-off play-off on 23 May 2026" (<https://en.wikipedia.org/wiki/2026%E2%80%9327_Women%27s_Super_League>)
- "only 1,274 people watched Crystal Palace beat Everton 1-0 on 6 September" (<https://en.wikipedia.org/wiki/2026%E2%80%9327_Women%27s_Super_League>)
- "Manchester United appointed Eva Olid as head coach on 5 August 2026" (<https://en.wikipedia.org/wiki/2026%E2%80%9327_Women%27s_Super_League>)
- "Arsenal's 1-1 draw with Manchester United on 19 September" (<https://en.wikipedia.org/wiki/2026%E2%80%9327_Women%27s_Super_League>)

Borrowed: "Things do not change; we change." from Walden, and On The Duty Of Civil Disobedience by Henry David Thoreau (<https://www.gutenberg.org/ebooks/205>).

### 37-metlife-final

| Defect | Seeded (wrong) text | True value | Source |
| --- | --- | --- | --- |
| d1 | Emiliano Martínez made 9 saves | Emiliano Martínez made 11 saves in the 2026 final, a record for a goalkeeper in a World Cup final. | <https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_final> |
| d2 | A crowd of 82,663 | The attendance at the 2026 World Cup final at MetLife Stadium was 80,663. | <https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_final> |
| d3 | Enzo Fernández was sent off in the 82nd minute | Enzo Fernández was sent off in the third minute of second-half stoppage time (90+3); the 82nd minute was his first yellow card. | <https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_final> |
| d4 | Ferran Torres scored in the 109th minute | Ferran Torres scored the only goal of the 2026 World Cup final in the 106th minute. | <https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_final> |
| d5 | the interval lasted 22 minutes | The half-time break at the 2026 final lasted 27 minutes and 22 seconds, against the 15-minute limit in the Laws of the Game. | <https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_final> |

Seeded as true (must hold):

- "Argentina failed to register a single shot in regulation time, which had never happened in a World Cup final before." (<https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_final>)
- "Spain had beaten France 2-0 in the semi-final" (<https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_final>)
- "they went into the final unbeaten in 37 matches" (<https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_final>)
- "Spain had 65% of the ball and twenty shots" (<https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_final>)

Borrowed: "The clever combatant looks to the effect of combined energy, and does not require too much from individuals." from The Art of War by Sun Tzu, translated by Lionel Giles (<https://www.gutenberg.org/ebooks/132>).

### 38-votes-at-sixteen

| Defect | Seeded (wrong) text | True value | Source |
| --- | --- | --- | --- |
| d1 | its third reading by 431 votes to 102 | The Commons passed the Representation of the People Bill at third reading on 2 September 2026 by 411 votes to 102. | <https://www.beyondthevote.co.uk/division/2416> |
| d2 | lost by 146 votes to 128 | The 2005 private member's bill from Stephen Williams was defeated by 136 votes to 128. | <https://en.wikipedia.org/wiki/Voting_age> |
| d3 | Malta's parliament voted unanimously for the same change in March 2016 | The Maltese parliament voted unanimously on 5 March 2018 to lower the voting age to 16 for general elections, making Malta the second EU member state to do so. | <https://en.wikipedia.org/wiki/Voting_age> |
| d4 | an Act that received royal assent on 15 January 2021 | The Senedd and Elections (Wales) Act 2020 received royal assent on 15 January 2020. | <https://en.wikipedia.org/wiki/Senedd_and_Elections_(Wales)_Act_2020> |

Seeded as true (must hold):

- "In 1999 an amendment from Simon Hughes to lower the voting age was defeated by 434 votes to 36." (<https://en.wikipedia.org/wiki/Voting_age>)
- "a Conservative amendment to block the Bill at second reading was defeated by 410 votes to 105 on 2 March" (<https://www.beyondthevote.co.uk/division/2267>)
- "the House of Keys approved the change by 19 votes to 4" (<https://en.wikipedia.org/wiki/Voting_age>)
- "Austria followed in 2007 and became the first member of the European Union to do so" (<https://en.wikipedia.org/wiki/Voting_age>)

Borrowed: "Every one is degraded, whether aware of it or not, when other people, without consulting him, take upon themselves unlimited power to regulate his destiny." from Considerations on Representative Government by John Stuart Mill (<https://www.gutenberg.org/ebooks/5669>).

### 39-logical-replication-reporting

| Defect | Seeded (wrong) text | True value | Source |
| --- | --- | --- | --- |
| d1 | `max_slot_wal_keep_size` defaults to 1 GB | max_slot_wal_keep_size defaults to -1, which means replication slots may retain an unlimited amount of WAL; a stalled subscriber can fill the primary's disk unless a limit is set. | <https://www.postgresql.org/docs/18/runtime-config-replication.html> |
| d2 | `wal_sender_timeout` defaults to 30 seconds | wal_sender_timeout defaults to 60 seconds. | <https://www.postgresql.org/docs/18/runtime-config-replication.html> |
| d3 | It defaults to one day | idle_replication_slot_timeout defaults to zero, which disables the idle-timeout invalidation of replication slots; idle slots are kept until someone drops them. | <https://www.postgresql.org/docs/18/runtime-config-replication.html> |
| d4 | The default for `max_sync_workers_per_subscription` is 4 | The default for max_sync_workers_per_subscription is 2 (4 is the default of max_logical_replication_workers). | <https://www.postgresql.org/docs/18/runtime-config-replication.html> |

Seeded as true (must hold):

- "The default for `max_replication_slots` is 10" (<https://www.postgresql.org/docs/18/runtime-config-replication.html>)
- "`checkpoint_timeout` is five minutes by default" (<https://www.postgresql.org/docs/18/runtime-config-wal.html>)
- "the default for `max_logical_replication_workers` is 4" (<https://www.postgresql.org/docs/18/runtime-config-replication.html>)
- "From PostgreSQL 18 the default `streaming` option for a new subscription is `parallel`" (<https://www.postgresql.org/docs/18/sql-createsubscription.html>)

### 40-hpa-ingest-workers

| Defect | Seeded (wrong) text | True value | Source |
| --- | --- | --- | --- |
| d1 | That version was released on 19 August 2026 | Kubernetes v1.37 (Garhwal) was released on 26 August 2026. | <https://kubernetes.io/blog/2026/08/26/kubernetes-v1-37-release/> |
| d2 | The autoscaler evaluates its metrics every 30 seconds by default | The HorizontalPodAutoscaler controller's default sync period (--horizontal-pod-autoscaler-sync-period) is 15 seconds. | <https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/> |
| d3 | The per-autoscaler `tolerance` field has been stable since v1.36 | Configurable HPA tolerance (the HPAConfigurableTolerance feature) has been stable since Kubernetes v1.37; it was first available in v1.33. | <https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/> |
| d4 | By default the stabilization window for scaling down is 600 seconds | The default stabilization window for scaling down is 300 seconds (5 minutes). | <https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/> |

Seeded as true (must hold):

- "it is the release in which the `metrics.k8s.io` API graduated to Stable" (<https://kubernetes.io/blog/2026/08/26/kubernetes-v1-37-release/>)
- "within a tolerance of 10% by default" (<https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/>)
- "the default policy adds at most 4 pods or 100% of the current replicas every 15 seconds" (<https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/>)
- "the CPU initialization period, which is 5 minutes by default" (<https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/>)

## Run-to-run variance

```sh
uv run python -m eval agreement eval/results/<A>-reports eval/results/<B>-reports   # free
uv run python -m eval variance eval/results/<stamp>-reports                          # costs ~$5
```

`agreement` matches the fact-checked claims of two saved runs by span overlap
and reports how often their verdicts agree, plus how many claims only one run
extracted. `variance` holds one saved run's claims fixed and runs the
fact-checker again three ways: the same judge input sent twice, research with
search and pages replayed from a first pass, and research with live search. It
prints per-document progress, so keep the machine awake while it runs.

December 2026, smoke set: two runs agreed on 109 of 121 matched verdicts (90%),
with 4-12 claims per pair extracted by only one run. On fixed claims: judge
46/46, replayed research 44/46, live search 44/46 (the same two claims). The
main cause is extraction.

## Judging some repeats, adding repeats later

Catch rates and false alarms are scored in code; only precision, citation
validity and rebuttal strength need the judge, which is about 40% of a judged
run's cost. So a multi-run evaluation can judge one repeat and score the rest
in code:

```sh
# Repeat 0, judged. Read it before going on.
uv run python -m eval run -p baseline -p full=eval.live:full --llm eval.live:make_llm \
    --judge --docs 31,32,33,34,35,36,37,38,39,40 --max-cost 25 --concurrency 3 \
    --out eval/results/publish
# Repeats 1 and 2, not judged, added to it.
uv run python -m eval run -p baseline -p full=eval.live:full --llm eval.live:make_llm \
    --repeats 2 --first-repeat 1 --docs 31,32,33,34,35,36,37,38,39,40 --max-cost 20 \
    --concurrency 3 --out eval/results/publish
# One result set: Wilson intervals over all repeats, judged metrics from repeat 0.
uv run python -m eval merge eval/results/publish/<first>.json eval/results/publish/<second>.json \
    --out eval/results/publish
```

`--judge-repeats N` does the same in one invocation (judge repeats below N
only). The table's caption says when judged metrics come from fewer repeats.
