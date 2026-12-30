"""
The harness made the same mistake the product did, one level up.

The product published four quality scores the model had guessed and the UI
called them counted. `score.py` published two figures a judging phase had never
produced, because a missing judgment defaulted to a verdict: `[True]` for "were
the cited pages fetchable", `False` for "is this claim supported". Those
defaults were then averaged into `all_cited_pages_unfetchable` (1.0) and
`support_rate_*` (0.0) for the committed comparison, where the citation-support
phase had not run at all.

Nothing in the harness suite noticed, because nothing in the harness suite
asserts a published figure -- halving `entropy_norm` leaves all of its tests
green. These are the first that fail when a default stands in for a finding.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from eval_sop.score import (
    _json_safe,
    _judged_support,
    _missing_all,
    _missing_any,
    _supported,
)

RESULTS = Path(__file__).resolve().parents[2] / "RESULTS.md"
JUDGMENTS = Path(__file__).resolve().parents[1] / "results" / "judgments.jsonl"
CLAIM_ROWS = Path(__file__).resolve().parents[1] / "results" / "claims_judged.json"


@pytest.mark.parametrize("miss", [None, [], ()])
def test_an_unreported_fetch_is_null_not_a_failure(miss):
    """
    The old default was `[True]`: never checked read as "every cited page was
    unfetchable". Of the two readings available for no data, it picked the one
    that looks like a finding.
    """
    assert _missing_all(miss, ["https://a.example/1"]) is None
    assert _missing_any(miss) is None


@pytest.mark.parametrize(
    ("miss", "expect_all", "expect_any"),
    [
        ([True, True], True, True),
        ([True, False], False, True),
        ([False, False], False, False),
        ([False], False, False),
    ],
)
def test_a_reported_fetch_is_summarised_both_ways(miss, expect_all, expect_any):
    assert _missing_all(miss, ["https://a.example/1"]) is expect_all
    assert _missing_any(miss) is expect_any


def test_the_pair_that_cannot_both_be_true_is_unreachable():
    """
    `all_evidence_missing` and `any_evidence_missing` disagreed in 115 of the
    127 committed claim rows -- every cited claim said all its pages failed and
    that none of them did. No measurement can say that, so the pair itself is
    the detector: if it is ever reachable again, a default has crept back in.
    """
    urls = ["https://a.example/1"]
    for miss in (None, [], [True], [False], [True, True], [True, False], [False, True]):
        a, b = _missing_all(miss, urls), _missing_any(miss)
        assert not (a is True and b is False), f"impossible pair reachable for {miss!r}"


def test_a_claim_is_unsupported_only_once_a_judge_has_actually_run():
    """
    The distinction the published 0.0 lost. An uncited claim IS unsupported --
    but that is a verdict, and a verdict needs a judge that ran.
    """
    assert _supported([], [], judge_ran=False) is None
    assert _supported([], ["https://a.example/1"], judge_ran=False) is None
    assert _supported([True], ["https://a.example/1"], judge_ran=False) is None
    # Ran, and the claim cited nothing: a real False.
    assert _supported([], [], judge_ran=True) is False
    # Ran, claim has citations, not reached yet: still unmeasured.
    assert _supported([], ["https://a.example/1"], judge_ran=True) is None
    # Ran and reported.
    assert _supported([True, False], ["https://a.example/1"], judge_ran=True) is True
    assert _supported([False, False], ["https://a.example/1"], judge_ran=True) is False


@pytest.mark.parametrize("bad", [float("nan"), math.inf, -math.inf])
def test_an_undefined_statistic_is_written_as_null_not_as_a_bare_token(bad):
    """
    `cohen_kappa` is undefined when both judges agree on everything, and said so
    with `float("nan")`. Python writes that as a bare `NaN`, which `json.loads`
    accepts and `jq`, `JSON.parse` and most everything else reject -- so the
    committed `summary.json` is not valid JSON at all.
    """
    text = json.dumps(_json_safe({"kappa": bad, "kept": 0.5}))
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text) == {"kappa": None, "kept": 0.5}
    # And the file must still parse under a strict reader.
    json.loads(text, parse_constant=_reject)


def _reject(token):  # pragma: no cover - only runs if the guard above fails
    raise AssertionError(f"non-standard JSON token: {token}")


def test_committed_evidence_that_is_not_a_measurement_is_documented_as_such():
    """
    The code is fixed, but `results/` still holds figures produced by the old
    defaults, and regenerating them would rewrite tracked evidence against an
    empty page cache. The honest alternative is a caveat that cannot silently
    drift from the data, so this ties the two together: while the committed
    rows still carry the impossible pair, RESULTS.md has to say so.
    """
    if not (CLAIM_ROWS.exists() and JUDGMENTS.exists()):
        pytest.skip("committed results not present in this checkout")

    rows = json.loads(CLAIM_ROWS.read_text(encoding="utf-8"))
    contradictory = [
        r
        for r in rows
        if r.get("all_evidence_missing") is True and r.get("any_evidence_missing") is False
    ]
    support_records = [
        json.loads(line)
        for line in JUDGMENTS.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("kind") == "support"
    ]

    if not contradictory or support_records:
        pytest.skip("results regenerated after the fix; the caveat is no longer needed")

    prose = RESULTS.read_text(encoding="utf-8")
    assert "not measurements" in prose, (
        "committed results still carry unmeasured figures, but RESULTS.md no "
        "longer warns that they are not measurements"
    )
    for key in ("all_cited_pages_unfetchable", "support_rate_"):
        assert key in prose, f"RESULTS.md does not name the affected key {key}"


def test_the_judge_has_to_have_reached_THIS_run_not_merely_some_run():
    """
    The first version of this fix keyed "has this judge run?" on the judge's
    name across the whole comparison. `support_nli` is resumable -- it seeds
    `done` from the existing file and flushes after each record -- so a judge
    part-way through has reached some runs and not others, which is its normal
    intermediate state. Keyed on the name alone, the first run judged turns
    every later run's uncited claims back into verdicts, and `support_rate`
    publishes 0.0 for a run the judge never saw: the same defect, one run at a
    time instead of all of them.
    """
    # Built by the real function from the real record shape, so this fails if
    # the granularity regresses -- asserting on a hand-built set would not.
    judg = [
        {"kind": "correct", "judge": "llama3.1:8b", "run": "search1|frames_1|1"},
        {"kind": "support", "judge": "deberta-v3-large", "run": "search1|frames_1|1",
         "claim": "c", "supported": True, "evidence_missing": False},
    ]
    judged = _judged_support(judg)
    assert judged == {("deberta-v3-large", "search1|frames_1|1")}, (
        f"judged_support is not keyed per (judge, run): {judged!r}"
    )
    reached = ("deberta-v3-large", "search1|frames_1|1") in judged
    unreached = ("deberta-v3-large", "search1|frames_2|1") in judged
    assert reached and not unreached, "test setup no longer models a partial run"

    # The run the judge reached: an uncited claim there is a real verdict.
    assert _supported([], [], judge_ran=reached) is False
    # A run it has not reached: unmeasured, however many other runs are done.
    assert _supported([], [], judge_ran=unreached) is None
    assert _supported([], ["https://a.example/1"], judge_ran=unreached) is None
