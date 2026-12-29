---
name: record-a-new-demo-run
description: Record a new demo run, or decide whether to. Use before running scripts/record_demo_run.py, before changing frontend/public/demo/run.json or anything that reads it, before quoting a figure from the recorded run, and whenever asked to refresh, re-record or fix the demo. This is the only operation here that spends unmetered real money and rewrites what the public page shows.
---

# Record a new demo run

`frontend/public/demo/run.json` is a real recording of one real research run,
and the hosted page replays it. There is no backend deployed, so **this file is
the entire public demo.** Replacing it costs real money on a live model and
takes four to five minutes.

Read all of this before running anything.

## First: are you sure you need a new recording?

Most reasons to re-record are not reasons to re-record.

- **A figure in the recording looks wrong.** It probably is. The run predates
  the change that made three of the four quality scores counted rather than
  generated, so its `contradiction_rate: 0.12`, `source_diversity_score: 0.52`
  and `overall_quality_score: 0.58` are the Critic model's self-report. That is
  documented in `README.md` and in `RESULTS.md`. **Documenting the era of a
  figure is almost always the right fix, not spending money to replace it.**
- **The schema changed.** Check the page still renders first. The frontend
  tolerates missing fields; a recording is not invalid because a new optional
  field is absent.
- **You want different content.** That is a real reason. Say so explicitly, and
  pick the question deliberately — see below.

Never hand-edit `run.json` to make a number look better. It is evidence of a
real run; editing it makes it evidence of nothing.

## What it costs, and why nothing stops you

```bash
python scripts/record_demo_run.py --dry-run          # no model, no spend
```

It still wants a `.env` to exist before it will do anything at all — without one
it exits on `No .env found` before reaching the dry run.

The live path needs an explicit flag:

```bash
python scripts/record_demo_run.py --i-want-to-spend-real-money \
  --query "your question" --mode general --rounds 2 --budget 120000
```

That flag exists because **this script is not metered.** Unlike `eval_sop/`,
which puts every call through a spend ledger with a USD cap and a run lock,
this one has no ledger, no cap and no lock. It reads `ANTHROPIC_API_KEY` from
`.env` or the ambient environment, so without the flag an exported key could be
spent by running the file by accident. The recorded run cost **$0.49 over 78,591
tokens** on Sonnet 4.5; a longer question costs more, and nothing will stop it.

It needs both keys in `.env`: `ANTHROPIC_API_KEY` to think and
`TAVILY_API_KEY` to search. Tavily's free tier bills by credit —
`TAVILY_SEARCH_DEPTH=basic` is 1 credit per search and `advanced` is 2, and a
report issues 10 to 15 searches.

## What the recorder refuses to write

It fails closed rather than publishing an unhealthy or unsafe artifact:

- **A key-shaped string anywhere in the payload.** A recording is a file in a
  public repository; a leaked key there is a leaked key.
- **Over 4 MiB.**
- **No citations**, or **no claims extracted.** A run that produced nothing is
  not a demo. This guard is why the original "every claim was silently
  discarded" defect could not have become the showcase.

If it refuses, do not work around it. The refusal is the feature.

## Pick the question deliberately

The current one — "Do AI coding assistants actually make software developers
more productive?" — was chosen because **the evidence genuinely conflicts.** The
run surfaced the METR randomised controlled trial, where developers took 19%
longer with AI assistance while perceiving a 20% speedup, against vendor studies
claiming 20–50% gains.

A question every source agrees on demonstrates nothing this pipeline does that
one search would not. The contradiction map, the confidence spread and the
triangulation are the product. Choose a question that exercises them.

Expect the new run to look *worse* than you want. The recorded one reports 41
of 60 claims at low confidence and did not converge. That is the pipeline
reporting honestly on thin evidence, and it is the most credible thing on the
page.

## After recording

1. `git diff --stat frontend/public/demo/run.json` — confirm it changed and the
   size is sane.
2. Open the replay locally (`cd frontend && npm run dev`) and watch it through.
   The banner must still say it is a replay.
3. **Reconcile every figure the documents quote from it.** `README.md` has a
   whole table of them — duration, rounds, sources, claims, tokens, cost,
   quality scores, confidence spread, convergence. Each is a number from this
   file. Run the `check-a-quality-number` skill.
4. Say in the commit message what the run cost and what question it asked.

## What this skill does not cover

Re-recording does not fix the citation defect. The Writer is handed two
different `[N]` numbering schemes and raw URLs in the claims context, so inline
citations can reference URLs absent from the numbered list — in the current
recording, 13 of 17. A new run will reproduce it. That is defect 1 in
`CLAUDE.md`.
