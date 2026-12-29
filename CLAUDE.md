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
- `tests/` — 102 tests. `eval_sop/tests/` — 102 more.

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

`coverage_score` stays the model's on purpose. "Are the sub-questions well
answered" is not arithmetic, and computing it would be the same mistake
pointing the other way.

The model's own four answers are still recorded as `model_reported_*` on
`CriticAgentOutput`, and `eval_sop/score.py` reads them through
`self_reported()`. Do not remove either half: that function grades self-report
against measurement, and with only the computed value it compares a number with
itself and reports perfect agreement.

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

It exits 2 so the message reaches the agent rather than the void. Around 100 ms,
nearly all of it interpreter startup — it varies by machine, so measure it on
yours rather than trusting this number.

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

pytest tests               # 102 — the product
pytest eval_sop/tests      # 102 — the harness
pytest                     # both, 204; there is no testpaths setting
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

## Four known defects. Do not quietly fix them

1. **The citation list is truncated to 30 while the inline citations are not
   drawn from it** (`writer_agent.py:254` renders, `:460` stores). In the
   recorded run, 13 of the 17 inline-cited URLs are absent from the list. The
   root cause is not the truncation: the Writer is handed two different `[N]`
   numbering schemes — the citation list and the claims context — and raw URLs
   in the second. Fixing it means reconciling those, not raising the cap.
2. **The spend guard is HTTP-only.** `api/worker.py:65` takes `api_key` with no
   budget check of its own and passes it into the pipeline at `:97`. Anything
   that can enqueue directly bypasses the rate and budget checks. Acceptable
   for a single operator, not for a shared deployment. Recorded in `RESULTS.md`
   as accepted-not-fixed.
3. **`coverage_score` is only weakly validated.** It is the model's judgement —
   in the prompt's words, what fraction of the sub-questions are well-answered.
   `eval_sop` compares it against a structural floor — did each sub-question get
   at least one claim — which is a different quantity, and against independent
   correctness labels (AUROC 0.64 and 0.80, n=12, both intervals spanning
   chance). A weak check, not no check; do not quote it as validated.
4. **`eval_sop.score analyze` rewrites git-tracked evidence.** It overwrites
   `summary.json`, `per_run.json`, `claims_judged.json` and
   `claims_for_optional_human_review.csv` in place. It very nearly reproduces
   them — on this machine the only substantive difference across a re-run was a
   Spearman p-value in its sixteenth significant figure
   (`0.14255727844861932` against `...926`), the rest being CRLF churn on
   Windows. So the committed numbers are sound, but **running the analyser
   dirties the tree**, and a careless `git add -A` afterwards commits
   line-ending noise over the study's own evidence. Recover with
   `git checkout -- eval_sop/results/`.

Each is documented where a reader meets it. If you fix one, update the README,
`RESULTS.md` and this file in the same commit.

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
