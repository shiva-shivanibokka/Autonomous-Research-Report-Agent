# Autonomous Research Report Agent

A multi-agent pipeline that researches the open web and writes cited,
quality-scored reports. Seven agents in a LangGraph graph, a FastAPI backend, a
Next.js frontend, and a separate evaluation harness under `eval_sop/`.

Read [`docs/working-with-ai-tools.md`](docs/working-with-ai-tools.md) before
changing anything that produces a number. It explains the defect this whole
codebase is organised around.

## Where things are

- `agents/` — one file per agent, plus `schemas.py` (every boundary is a
  Pydantic model) and `graph.py` (topology and the re-research loop).
- `agents/llm_client.py` — the provider-agnostic BYOK client. Keys live in a
  contextvar, never in the database.
- `api/` — FastAPI app, job store, Celery worker, inline runner, metrics.
- `eval_sop/` — the evaluation harness. **A separate suite that shares no files
  with `tests/`.** It grades the product; it is not part of it.
- `frontend/public/demo/run.json` — a real recorded run, replayed by the hosted
  page. There is no backend deployed.
- `tests/` — 150 tests. `eval_sop/tests/` — 138 more.

## The one rule that must never break

**A number this product publishes is counted from data, or it is labelled as a
model's opinion. It is never both, and it is never neither.**

Three of the four quality scores used to be the Critic model's estimate of
quantities its own prompt defined as arithmetic. One of them shipped
demonstrably wrong — the recorded demo reports `contradiction_rate: 0.12` while
carrying an empty contradiction map.

Today, in `agents/critic_agent.py`:

| score | source |
|---|---|
| `contradiction_rate` | counted — contested claims ÷ all claims |
| `source_diversity_score` | counted — normalised entropy over cited hosts |
| `overall_quality_score` | counted — the average of coverage and diversity |
| `needs_more_research` | counted — `COVERAGE_THRESHOLD` / `QUALITY_THRESHOLD` |
| `coverage_score` | **the model's judgement**, and labelled as such in the UI |
| `converged` | counted — whether the counted bar was met |

`coverage_score` stays the model's on purpose. "Are the sub-questions well
answered" is not arithmetic, and computing it would be the same mistake
pointing the other way.

The model's own four answers are still recorded as `model_reported_*` on
`CriticAgentOutput`, and `eval_sop/score.py` reads them through
`self_reported()`. Do not remove either half: that function grades self-report
against measurement, and with only the computed value it compares a number with
itself and reports perfect agreement.

### The version is how a reader tells which it is

`QualityReport.schema_version` is **"2.0"**. At "1.0" all four scores were the
model's own estimate; from "2.0" three are counted and only coverage is its
judgement.

Move it whenever a score changes source. The commit that introduced the
counting did not, and the bill came the same day: the hosted page replays a
recording from the 1.0 era, so the UI had no way to tell the two apart and told
every visitor that four self-reported numbers had been counted in code. Three of
those claims were refutable from the same screen — the "mean of coverage and
diversity" was not the mean of the two figures beside it, and a "counted"
contradiction rate of 12% is not a whole number of 60 claims.

On the wire an opinion and a measurement are both just a float. This field is
the only thing that distinguishes them, which is why
`frontend/components/QualityPanel.tsx` reads it rather than assuming, and treats
anything below 2.0 as self-reported — under-claiming is the safe direction.
`tests/unit/test_regressions.py` pins the version against the marker of the 2.0
era (the `model_reported_*` fields), so reverting either half fails a test.

### A default is not a measurement

The same mistake the product made with self-reported scores, the eval harness
made with missing ones. `score.py` filled in a verdict when a judging phase had
produced nothing — `missing.get(text, [True])` for "were the cited pages
fetchable", and `False` for "is this claim supported" — and those defaults flowed
straight into published figures. The citation-support phase never ran for the
committed comparison, so `all_cited_pages_unfetchable` was published as 1.0 and
`support_rate_*` as 0.0, neither of them measured. The giveaway was a pair of
fields that contradicted each other in 115 of 127 rows, which no real
measurement can do.

So: **when you do not know, write `null`.** Not 0, not False, not the
conservative-looking option. A reader cannot tell a cautious default from a
finding, and an aggregate silently turns the default into one. If you add a
statistic, make its "not yet computed" state distinguishable from every value it
can legitimately take, and never let an aggregate average over the difference.

`results/summary.json` as committed still carries those figures; RESULTS.md §2d
says which keys to disregard and why they were not regenerated.

### Don't declare an observation you don't make

Same family as the rule above, in the monitoring. `api/metrics.py` declared
sixteen metrics; the product incremented three. The other thirteen were
exported, scraped every 15 seconds, and always zero — which a dashboard reads
as "nothing is happening", not as "nobody wrote this". Six of the seven alert
rules were keyed to them, so four could never fire whatever the system did, and
`NoPipelineActivity` (`rate(completions[1h]) == 0` over a counter nothing
increments) was permanently true. An alert that cannot fire is worse than no
alert: it is cover that is not there, and only an incident reveals it.

Nothing caught it because a dead metric breaks nothing — it imports, serves and
scrapes exactly like a live one. So: **a metric goes in the same commit as the
code that writes it, and an alert in the same commit as the metric it reads.**
`tests/unit/test_metrics_are_real.py` fails on a metric nothing increments, on
an alert naming a metric the product does not export, and on a `quantile`
selector, which matches nothing on a Histogram.

The thirteen were deleted, not wired up. The pipeline already records duration,
tokens, cost, quality and rounds in `ResearchState` and the per-run telemetry,
so the data exists if someone wants to export it — but exporting it is a
feature, and leaving the declarations up meanwhile is the part that misleads.

Before you touch any score, run the `check-a-quality-number` skill.

## The hook that watches the rule

`.claude/hooks/published-numbers-need-a-source.py` runs after every edit. It
parses `agents/critic_agent.py` and `agents/writer_agent.py` and reports any
field of a published model (`CriticAgentOutput`, `QualityReport`) that is
assigned straight from the parsed model output, unless that field is listed in
`.claude/hooks/known-passthroughs.json` with a reason.

It catches the answer however it is dressed: through a chain of locals, a tuple
unpack, `float(...)`, a ternary, arithmetic with a constant, a subscript off
`model_dump()`, or a `**` expansion. The first version matched only the root of
an attribute chain and missed all of them, including the plain
`coverage = result.coverage_score` that `critic_agent.py` actually uses.

It stays silent on a value the code *computes* from the one approved judgement —
`overall_quality(coverage, diversity)` — because the arithmetic there is the
code's own. A version that reported those taught the reader to allowlist a
computed field, which is the habit this hook exists to break.

**The gap it still has:** construction inside a helper, with the response passed
as an argument. The scan is per-function and does not follow calls. Keep the
construction beside the call that produced the answer; that convention is what
makes the hook work.

Read what it does literally. It catches **a model value reaching a published
field**. It does not know whether a counted value is counted *correctly* — a
`contradiction_rate()` that returns `0.42` unconditionally passes the hook and
fails `tests/unit/test_regressions.py` instead. Fifteen shapes were planted,
eleven that must be caught and four that must stay silent; all behave. The hook
makes you look; the tests decide. It is also silent about `api/` and the
frontend: by then the value is already published.

It exits 2 so the message reaches the agent rather than the void. Around 100 ms
here (median 106 over 7 runs), of which bare interpreter startup is about half
(51 ms), not "nearly all" as this line used to claim — the AST walk is the rest.
Measure it on yours; a reviewer on this same machine got 230 ms by timing it
through a shell, so the method matters as much as the machine.

`.claude/settings.json` registers it in exec form: `"command": "python"` with
the script path in `"args"`. That form spawns the executable directly, with no
shell, so **`python` has to resolve on PATH or the hook fails silently** — there
is no error anywhere, it simply never runs. It resolves here because this
machine has Anaconda's Python on PATH (`python3` does not resolve on Windows and
would be dead). If you move this repo to a machine where `python` is not on
PATH, use `py` or a full interpreter path. Checked: `python` and `py` both spawn
in exec form; `python3` does not.

## Single sources of truth

- **Test counts** come from `pytest --collect-only`, never from memory.
  `tests/unit/test_doc_claims.py` pins the counts written in `README.md` and in
  this file to the real ones, so a stale number fails a test instead of
  misleading a reader.
- **Quality-score definitions** live in `agents/critic_agent.py`. The harness
  copy in `eval_sop/quality_metrics.py` is pinned to it by
  `test_the_product_and_the_eval_harness_agree_on_diversity`. Change one and
  that test fails — which is the intent.
- **Study figures** in `RESULTS.md` come from `python -m eval_sop.score
  analyze`. Read defect 4 below before you run it: it rewrites committed files,
  and it does not reproduce them byte for byte.

## Commands

```bash
pip install -r requirements.txt -r requirements-dev.txt   # pytest is in the dev file

pytest tests               # 150 — the product
pytest eval_sop/tests      # 138 — the harness
pytest                     # both, 288; there is no testpaths setting
ruff check . && ruff format --check .

uvicorn api.main:app --reload        # http://localhost:8000/docs
cd frontend && npm install && npm run dev
```

`python -m eval_sop.score analyze` recomputes the study summary and spends
nothing. Its argument parsing is positional and unguarded, so **any** argv it
does not recognise — `--help` included — falls through to `analyze` and
rewrites the result files. `python scripts/record_demo_run.py` **spends real
money and rewrites the public demo** — see the `record-a-new-demo-run` skill
first.

## Environment

There is no virtualenv here. This runs on the system Anaconda interpreter
(Python 3.12.3). `TAVILY_API_KEY` is required for anything that searches; the
LLM key is supplied per request by the UI and is never stored. Neither test
suite needs a network, a database or a key, which is why CI runs both.

## Known defects

Three of the four recorded here were fixed on 2026-12-29, along with a fifth
found while fixing them. Each fix is described where a reader meets it; this is
the index. If you fix the remaining one, update the README, `RESULTS.md` and this
file in the same commit.

### Fixed

1. **The citation list was truncated to 30 while the inline citations were not
   drawn from it.** In the recorded run, 13 of 17 inline-cited URLs are absent
   from the list, so a reader could not check them. The root cause was never the
   truncation: the Writer was handed two `[N]` numbering schemes in one prompt --
   `_build_claims_context` numbered claims `[1]`, `[2]` and listed their raw
   URLs, while the citation list numbered URLs `[1]`, `[2]` independently -- and
   was then told to "cite sources using their URLs", so it copied URLs out of
   the claims. Reconciled, not re-capped: claims are now labelled `Claim N` and
   carry citation numbers instead of URLs, `[N]` means a citation and nothing
   else, and `_citations_for_the_report` puts every source an approved claim
   relies on at the front of the list and renumbers from 1. The cap only ever
   drops sources nothing referenced, and yields entirely if the claims cite more
   than 30. A URL that matches no retrieved source at all is shown to the
   Writer on a labelled, uncitable line rather than dropped: `Claim.source_urls`
   is model output, so the first version of this fix silently discarded anything
   that was not a byte-exact key of `state.all_sources` -- which meant a claim
   resting on an invented URL arrived looking unsourced, under a prompt that
   also forbids writing URLs inline. Cosmetic variation (trailing slash, host
   case, `#fragment`) is matched rather than lost, via `_match_key`.
   `tests/unit/test_citations_resolve.py`.

   The recorded run's report still shows the old behaviour: it was written by
   the old prompt and is kept as evidence, not regenerated.

2. **The spend guard was HTTP-only.** `api/worker.py` took `token_budget`,
   `max_rounds` and `api_key` as plain arguments and passed them into the
   pipeline unchecked, so anything that could enqueue a task set its own budget.
   The worker now validates through `ReportRequest` -- the same declaration the
   HTTP caller is held to, not a copy of the numbers, so the two entry points
   cannot drift. A keyless job is refused too, by the same question
   `api/main.py` asks -- the `ALLOW_SERVER_KEY_FALLBACK` rule moved to
   `config/spend.py` so neither entry point parses the environment variable
   itself. The per-IP rate limit is still HTTP-only and honestly so: a queue
   consumer has no caller IP to count.
   `tests/unit/test_worker_enforces_the_budget.py`.

3. **`eval_sop.score analyze` destroyed evidence when asked for help.** The
   dispatch was `if argv[0] == "judge" ... elif "support" ... else: analyze()`,
   so every argv that was not one of two exact words fell through to the single
   branch that rewrites git-tracked results -- a typo, `--canary` alone, and
   `--help` most of all. With no arguments it raised IndexError on `argv[0]`
   first. The dispatch is now explicit, unknown options are refused with exit 2,
   and `--help` prints usage that says analyze overwrites tracked files.
   `eval_sop/tests/test_cli_cannot_destroy_evidence.py` proves it with
   `analyze` stubbed -- a test that a destructive path is closed must not take
   the path to find out.

   Running `analyze` deliberately still rewrites `eval_sop/results/`, and it no
   longer reproduces the committed numbers: the "a default is not a measurement"
   fix turns `all_cited_pages_unfetchable` from 1.0 to null in two conditions,
   `support_rate_*` from 0.0 to null in two, and
   `judge_agreement_on_eval_items.support.n` from 12 to 0, and clears the
   impossible fetch pair from 115 of 127 claim rows. Those changes are the
   point. The committed file keeps the old values because on a fresh checkout
   `eval_sop/cache/` is gitignored and empty, so a re-run would blank the CSV's
   page excerpts rather than improve anything. `RESULTS.md` §2d names every
   affected key. Recover with `git checkout -- eval_sop/results/`.

4. **The quality report invented four scores when the Critic was absent.**
   Found while fixing 1. `coverage_score`, `source_diversity_score`,
   `contradiction_rate` and `overall_quality_score` each fell back to a literal
   -- 0.5, 0.5, 0.0, 0.5 -- published in the same fields, under the same
   `schema_version`, as scores the Critic had produced. A reader cannot tell
   them apart, and `contradiction_rate: 0.0` reads as "no contradictions were
   found" when it means "nothing looked". The branch is unreachable today, since
   the graph runs `critic_review` before the writer on its one incoming edge,
   and that is precisely why it survived. It now raises with a message naming
   the cause instead of shipping a fabricated score.

### Not fixed, and not a bug to fix quietly

5. **`coverage_score` is only weakly validated.** It is the model's judgement --
   in the prompt's words, what fraction of the sub-questions are well-answered.
   `eval_sop` compares it against a structural floor (did each sub-question get
   at least one claim), which is a *different quantity*, and against independent
   correctness labels (AUROC 0.64 and 0.80, n=12, both intervals spanning
   chance). A weak check, not no check; do not quote it as validated.

   This one is not a defect in the code and has no fix to apply. Making the
   number stronger needs either more labelled data, or a decision to publish a
   second, counted coverage figure beside the judgement -- `structural_coverage`
   already exists in `eval_sop/quality_metrics.py` and `ResearchState` carries
   the sub-questions, so it is a few lines plus a schema bump. That is a change
   to what the product publishes, not a repair, so it is a decision to take
   deliberately rather than something to slip into a cleanup.

## Git

Commit directly to `main`. Write what changed and why it was wrong, not what
files moved. If a commit changes a published figure, say where the new figure
came from.

## How we work

- **Split the task into components, and build one at a time.** Not the whole
  feature in one pass.
- **After every component, an adversarial review** — a separate pass whose job
  is to prove the work wrong, reading the code rather than the explanation of
  it. On this repository that review has never come back empty, and it caught a
  diversity metric that scored a single blog post a perfect 1.00.
- **A test that cannot fail is decoration.** Break the code on purpose and
  watch the test fail before you trust it.
- **Verify, do not recall.** Run the command, read the line, recompute the
  number. Three of the defects above were found by running something that had
  only ever been reasoned about.
- **"I cannot reproduce this" is not "this is wrong."** When a figure resists
  derivation, the instrument is a suspect too.
