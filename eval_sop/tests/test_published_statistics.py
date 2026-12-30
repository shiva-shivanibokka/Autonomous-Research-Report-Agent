"""
Pins the harness's own statistics to hand-computed values.

Halving `entropy_norm` used to leave every test in `eval_sop/tests/` green; the
only thing that noticed was the product's cross-repo pin in
`tests/unit/test_regressions.py`, which works because the product happens to
carry an identical implementation. The harness's other published statistics
have no twin over there, so nothing checked them at all.

Expected values here are derived by hand in each docstring, not by calling the
function and recording what it said -- a test written the latter way pins
whatever the bug currently does.
"""

from __future__ import annotations

import math

import pytest

from eval_sop.quality_metrics import (
    contradiction_rate,
    domain_diversity,
    structural_coverage,
)


def _claim(urls=(), *, contradicting=0, context=None):
    return {
        "source_urls": list(urls),
        "contradicting_sources": contradicting,
        "context": context,
    }


def test_entropy_norm_matches_the_shannon_formula_by_hand():
    """
    Four citations over two hosts, 3 from one and 1 from the other:
        H = -(3/4·ln(3/4) + 1/4·ln(1/4)) = 0.5623351446
        entropy_norm = H / ln(4)        = 0.4056390622
    Evenly split, it is exactly 1.0; all one host, exactly 0.0.
    """
    skew = [
        _claim(["https://a.example/1", "https://a.example/2", "https://a.example/3"]),
        _claim(["https://b.example/1"]),
    ]
    expected = -((3 / 4) * math.log(3 / 4) + (1 / 4) * math.log(1 / 4)) / math.log(4)
    assert domain_diversity(skew)["entropy_norm"] == pytest.approx(expected)
    assert expected == pytest.approx(0.4056390622, abs=1e-9)

    even = [_claim(["https://a.example/1", "https://b.example/1"])]
    assert domain_diversity(even)["entropy_norm"] == pytest.approx(1.0)

    one = [_claim(["https://a.example/1", "https://a.example/2"])]
    assert domain_diversity(one)["entropy_norm"] == pytest.approx(0.0, abs=1e-12)


def test_a_single_citation_scores_zero_not_one():
    """
    One source is not triangulation. `unique_ratio` scores it 1.0 -- which is
    why the product does not use that definition -- so this pins the pair
    together: the two must disagree here, or the harness has quietly switched
    to the definition that rewards citing one blog post.
    """
    single = [_claim(["https://a.example/1"])]
    d = domain_diversity(single)
    assert d["entropy_norm"] == 0.0
    assert d["unique_ratio"] == 1.0
    assert d["n_citations"] == 1 and d["n_domains"] == 1


def test_no_citations_is_null_rather_than_zero():
    """Zero would be a score; there is nothing here to score."""
    d = domain_diversity([_claim([]), _claim()])
    assert d["entropy_norm"] is None
    assert d["unique_ratio"] is None
    assert d["n_citations"] == 0


def test_entropy_norm_never_publishes_negative_zero():
    """
    `-0.0` round-trips through JSON as `-0.0` and reads as a signed quantity in
    a figure that cannot be negative. The product's `source_diversity` adds 0.0
    for exactly this reason; the harness computes `-sum(...)` the same way and
    reaches the same artefact when every citation shares one host.
    """
    same_host = [_claim([f"https://a.example/{i}" for i in range(3)])]
    value = domain_diversity(same_host)["entropy_norm"]
    assert value == 0.0
    assert math.copysign(1.0, value) > 0, f"published {value!r}, a signed zero"


@pytest.mark.parametrize(
    ("contradicting", "expected"),
    [((0, 0, 0), 0.0), ((1, 0, 0), 1 / 3), ((1, 2, 0), 2 / 3), ((1, 1, 1), 1.0)],
)
def test_contradiction_rate_counts_claims_not_sources(contradicting, expected):
    """
    It is the fraction of CLAIMS with any contradicting source, so a claim with
    two contradictions counts once. Over n claims only k/n is reachable -- the
    property that showed the recorded 0.12 over 60 claims could not have been
    counted from them.
    """
    claims = [_claim(contradicting=c) for c in contradicting]
    assert contradiction_rate(claims) == pytest.approx(expected)


def test_contradiction_rate_of_nothing_is_null():
    assert contradiction_rate([]) is None


def test_structural_coverage_is_a_floor_not_a_semantic_match():
    """
    A sub-question counts as covered when some claim carries it verbatim as
    `context`. Two of three matched is 2/3; a near-miss string does not count,
    which is what makes this a floor.
    """
    subs = ["q one", "q two", "q three"]
    claims = [_claim(context="q one"), _claim(context="q two"), _claim(context="q THREE")]
    assert structural_coverage(subs, claims) == pytest.approx(2 / 3)
    assert structural_coverage([], claims) is None
    assert structural_coverage(subs, []) == 0.0
