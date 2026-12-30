# Don't ask a model for arithmetic

Notes for the next engineer working on this pipeline with an AI coding tool —
and for anyone building something where a model reports on its own work.

This repository shipped four quality scores on its own output. Three of them
were the model's estimate of quantities the code could have counted exactly,
and one of those three was visibly wrong in the recording committed as the
demo. Nothing was broken. No test failed. The numbers were simply opinion,
printed in a panel that looks like instrumentation.

The lesson is narrow enough to act on: **if a quantity is arithmetic, compute
it. Ask the model only for judgement.** The rest of this explains how to tell
the two apart, because that is the part that takes practice.

---

## What happened here

`agents/critic_agent.py` asks a model to review the research and return five
things. The prompt defines them:

```
- coverage_score: What fraction of the sub-questions are well-answered? (0.0-1.0)
- source_diversity_score: How varied are the source domains? High = many different domains. (0.0-1.0)
- overall_quality_score: Weighted average of coverage and source diversity (0.0-1.0)
- contradiction_rate: What fraction of claims have contradictions? (0.0-1.0)
- needs_more_research: true if coverage_score < 0.70 OR overall_quality_score < 0.65
```

Read those five as a reviewer rather than as an author. Four of them are not
questions at all:

- `contradiction_rate` is a division. Every `Claim` in `agents/schemas.py`
  carries `contradicting_sources: int`. Counting them is one line.
- `source_diversity_score` is a property of a list of URLs. The domains are
  right there.
- `overall_quality_score` is described, in the prompt, as an average of two
  other numbers. A model was asked to average two numbers.
- `needs_more_research` is an `if` statement. The prompt states the rule with
  both thresholds in it.

Only `coverage_score` needs a mind: "well-answered" is a judgement about
meaning, and no amount of counting produces it.

The model got one wrong in the direction that matters. The committed demo run
reports `contradiction_rate: 0.12` while shipping `"contradictions": []`. Be
precise about how far that goes: the artifact stores citations rather than
claims, so the rate cannot be recomputed from it — `RESULTS.md` carries the
substantive version, 0 of 60 claims contested and 0 contradictions mapped. A tool whose entire pitch is "every claim traces to
a source" was displaying a fabricated statistic about its own sources.

And there was a second, quieter defect behind it. `COVERAGE_THRESHOLD = 0.70`
and `QUALITY_THRESHOLD = 0.65` have sat at the top of `critic_agent.py` since
the repository's first commit, holding exactly the two numbers the prompt
states. Nothing ever read them:

```bash
git grep -n 'COVERAGE_THRESHOLD\|QUALITY_THRESHOLD'
```

Before the fix that printed two lines — both definitions, no uses. The rule
was recorded in code and applied by a prompt. The prompt's answer decided
whether to spend another research round, at roughly two minutes and a quarter
of a dollar each.

---

## Why the test suite was green

It was green because every test asserted the plumbing, and the defect was in
the semantics.

There were tests that the Critic's output reached the Writer, that the schema
validated, that the loop terminated. All true, all still true. None of them
could fail, because a number between 0.0 and 1.0 is a valid number between 0.0
and 1.0 whatever it means. The type system was satisfied. The contract was
satisfied. Nobody had written down what the number was supposed to *be*, so
nothing could check that it was that.

This is the shape to watch for. A field whose only specification lives in a
prompt has no specification. Prompts are not executable, they are not
versioned against behaviour, and nothing fails when a model ignores one.

---

## What catches it now

Four pure functions in `agents/critic_agent.py`, and the node that calls
them:

```python
contradiction_rate(claims)  # contested / total
source_diversity(claims)  # normalised entropy over cited hosts
overall_quality(coverage, diversity)  # the average the prompt promised
needs_more_research(coverage, overall)  # the thresholds, finally read
```

`coverage_score` is still the model's, deliberately. Computing it would be the
same mistake pointing the other way: inventing a number for something that
genuinely requires reading.

Two details that are easy to get wrong and worth copying:

**The model's answers are kept, not discarded.** `CriticAgentOutput` now
carries `model_reported_*` alongside the counted values, and
`eval_sop/score.py` — which exists to grade self-report against measurement —
reads them through `self_reported()`, falling back to the plain field for runs
recorded before the change. Recording them was not enough on its own: the
harness went on reading `cr["source_diversity_score"]` for a while after this
landed, which is the computed value, so it would have compared a measurement
with itself and reported perfect agreement for nothing. A review caught that
too. When you replace a model's output with a computation,
keep recording the output. You have just created the ground truth that makes
its errors measurable.

**Failure still counts.** When the Critic's model call raises, the pipeline
proceeds. It used to proceed reporting `0.6 / 0.6 / 0.6 / 0.0` — four invented
numbers. Diversity and contradiction rate need no model at all, so they are
counted even then, and the note says in plain words that the coverage figure is
a placeholder rather than a measurement. A degraded path is still a published
path.

Run the checks:

```bash
pytest tests/unit/test_regressions.py -q -k "diversity or contradiction or threshold or counted"
```

---

## The rule, and how to apply it to your own work

Go through every field a model fills in and sort it into one of three piles:

1. **Arithmetic** — a count, a ratio, an average, a threshold comparison, a
   max, a sum. Compute it. There is no version of "the model is quite good at
   this" that beats a division.
2. **Lookup** — a value that exists somewhere in your data or your
   configuration. Read it. A model asked to recall a number it was shown will
   sometimes recall a different one.
3. **Judgement** — relevance, tone, whether an argument holds, whether a
   question was answered. This is what models are for. Ask, and label the
   answer as the model's.

The test is one question: *could I write the assertion?* If you can write
`assert field == <expression over data>`, the expression belongs in the code
and the field does not belong in the prompt. If you cannot write the
assertion, you have found a real use for a model — and you should say so where
the number is displayed, as the UI in this repo now does on the coverage
meter.

The failure mode this prevents is specific and nasty. A fabricated judgement
reads as a judgement and a reader discounts it. A fabricated measurement reads
as a measurement, sits in a dashboard beside real ones, and gets quoted.

---

## Where this went wrong again, after we knew better

Worth reading, because the first fix was wrong and the way it was caught is
the actual transferable skill.

Diversity was first implemented as distinct domains ÷ distinct URLs. It is a
reasonable-sounding reading of "how varied are the source domains", it passed
its tests, and it is wrong in the one direction a quality score must never
err:

- one blog post, one URL → **1.00**, a perfect score
- twenty pages across two solid publishers → **0.10**
- every additional page from an already-cited site *lowers* the score

A metric monotonically punished for gathering more evidence, on a research
tool. It would have shipped. It was caught by an adversarial review whose
instruction was to attack the change rather than confirm it, and which checked
against this repository's own recorded data instead of against the reasoning.

Two things made the error avoidable, and both were ignored:

- `eval_sop/quality_metrics.py` already held **two** candidate definitions,
  `unique_ratio` and `entropy_norm`, side by side with a docstring for each.
  (Nothing in the file states why both exist — that much is inference — but
  both were there to be read.)
- `RESULTS.md` listed "compute contradiction_rate and source_diversity_score
  in code" as future work **and named that file**.

The repository had already done the thinking and left a pointer to it. The fix
reinvented the worse half from scratch. Its own measurements decide the
question — `eval_sop/results/summary.json`, over 12 real Critic calls:

| definition | mean computed | distance from the Critic's own 0.515 |
|---|---|---|
| `unique_ratio` (the first attempt) | 0.866 | mae **0.351** |
| `entropy_norm` (shipped) | 0.548 | mae 0.149 |

The habits that caught it, in order of how much they were worth: search the
repository for prior art before implementing a metric; have something
adversarial check the work against committed data rather than against your
explanation of it; and write the test that distinguishes your definition from
the plausible alternative, not the test that confirms the one you wrote.

The product and the harness are now pinned together by
`test_the_product_and_the_eval_harness_agree_on_diversity`, so they cannot
drift apart again.

---

## What this does not cover

Said plainly, because a guide that implies more coverage than it has is the
same defect in prose:

- **`coverage_score` is only weakly validated.** It is the model's judgement,
  now labelled as such. `eval_sop` compares it against a structural floor (did
  each sub-question get at least one claim), which is a different quantity, and
  scores it against independent correctness labels — AUROC 0.64 and 0.80 across
  two judges, n=12, both intervals spanning chance. That is a weak check, not
  no check, and not enough to rely on.
- **The committed demo still shows the old, self-reported numbers.** It is a
  real recording and re-recording it costs a paid API key. The README says so.
- **Nothing stops the prompt and the thresholds drifting apart again.** Both
  copies of the rule still exist. One test
  (`test_the_prompt_still_states_the_rule_the_code_applies`) asserts the prompt
  text still names the constants; it will not survive someone rewording the
  prompt.
- **This is not a defence against a model lying about its reasoning.** It only
  removes the numbers from the model's reach. The prose it writes about those
  numbers is still prose.

---

## The same discipline, in two other repositories

This repository and the two below hit the same class of defect from different
directions, and the three fixes are worth reading together — the third being the
one you are reading, described above:

- **[Autonomous-ML-Pipeline-Builder](https://github.com/shiva-shivanibokka/Autonomous-ML-Pipeline-Builder)**
  — a prompt told the model not to leak test data into training. Nothing
  enforced it, and the leak shipped in a downloadable artifact. Fixed with an
  AST check: *enforce the rule in code.*
- **[CodePilot-SWE](https://github.com/shiva-shivanibokka/CodePilot-SWE)** —
  published benchmark figures were restated from prose and memory. An external
  audit checked them against the committed data and made four findings — three
  figures it could not re-derive and one undisclosed caveat. Fixed with a single
  re-derivation command: *recompute every number you publish.* Read that one for
  how the audit's own correction turned out to be wrong.

Enforce the rule, count what is countable, re-derive what you publish. The
same instinct each time — **the model talks, the code decides.**
