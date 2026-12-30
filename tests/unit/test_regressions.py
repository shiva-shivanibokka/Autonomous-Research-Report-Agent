"""
Regression tests for bugs found by reading the code rather than by running it.

Every test here corresponds to a defect that shipped: the pipeline's own test
suite was green throughout, because each of these lives on a path that only
executes with a live database, a live LLM, or a re-research round.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import BaseModel

from agents.critic_agent import CriticStructuredOutput, needs_more_research
from agents.llm_client import (
    _max_tokens_param_for,
    compute_cost,
    extract_json,
)
from agents.schemas import (
    Claim,
    ConfidenceLevel,
    CriticAgentOutput,
    ResearchState,
    SearchAgentOutput,
    SearchResult,
)
from agents.tools.search_tool import _clamp_score
from api.database import _prepare_updates


# ---------------------------------------------------------------------------
# The database write that failed on every completed job
# ---------------------------------------------------------------------------
def test_completed_at_iso_string_is_coerced_to_datetime():
    """
    asyncpg's timestamptz codec raises TypeError on a str. Both job runners used
    to pass datetime.now(...).isoformat(), so the final write of every successful
    job threw — and the handler recording the failure threw the same way, leaving
    the job on 'running' forever.
    """
    _, values = _prepare_updates(
        {"completed_at": "2026-08-20T12:00:00+00:00", "status": "completed"}
    )
    assert isinstance(values[0], datetime)
    assert values[1] == "completed"


def test_completed_at_datetime_passes_through():
    _, values = _prepare_updates({"completed_at": datetime.now(UTC)})
    assert isinstance(values[0], datetime)


def test_update_rejects_unknown_column():
    """The SET clause is built by interpolation, so column names must be checked."""
    with pytest.raises(ValueError, match="unknown column"):
        _prepare_updates({"status = 'x'; DROP TABLE research_jobs; --": 1})


def test_update_serialises_json_columns():
    _, values = _prepare_updates({"report": {"title": "t"}})
    assert values[0] == '{"title": "t"}'


# ---------------------------------------------------------------------------
# Citations lost across a re-research round
# ---------------------------------------------------------------------------
def _source(url: str) -> SearchResult:
    return SearchResult(url=url, title=url, snippet="", relevance_score=0.9)


def test_citations_survive_the_re_research_loop():
    """
    increment_round() clears search_outputs, but approved claims from earlier
    rounds are kept. Building citations from search_outputs therefore dropped
    every round-1 source while the claims citing them stayed in the report.
    """
    from agents.graph import increment_round
    from agents.writer_agent import _build_citations

    state = ResearchState(query="q" * 12, max_rounds=2)

    # Round 1 finds a source.
    round_one = _source("https://round-one.example/a")
    state.search_outputs = [SearchAgentOutput(sub_question="sq1", results=[round_one])]
    state.all_sources[round_one.url] = round_one

    # The critic sends it round again; increment_round wipes search_outputs.
    import asyncio

    asyncio.run(increment_round(state))
    assert state.search_outputs == []

    # Round 2 finds a different source.
    round_two = _source("https://round-two.example/b")
    state.search_outputs = [SearchAgentOutput(sub_question="sq2", results=[round_two])]
    state.all_sources[round_two.url] = round_two

    cited = {c.url for c in _build_citations(state)}
    assert cited == {round_one.url, round_two.url}, (
        "round-1 sources must still be cited after the loop"
    )


# ---------------------------------------------------------------------------
# converged was hardcoded True
# ---------------------------------------------------------------------------
# The parametrised counterpart lives with the quality-score tests below: what
# `converged` means is now a question about the counted bar, so it needs the
# real Critic node and the stubbed-model helper defined down there.
def _critic_result(needs_more: bool) -> CriticStructuredOutput:
    return CriticStructuredOutput(
        flagged_claims=[],
        overall_quality_score=0.5,
        coverage_score=0.5,
        source_diversity_score=0.5,
        contradiction_rate=0.0,
        needs_more_research=needs_more,
        critic_notes="",
    )


def test_fact_checker_does_not_force_convergence():
    """Guards the specific line that used to lie: state.converged = True."""
    import asyncio

    from agents.fact_checker_agent import run_fact_checking

    state = ResearchState(query="q" * 12)
    state.converged = False
    state.critic_output = CriticAgentOutput(
        flagged_claims=[],
        approved_claims=[],
        overall_quality_score=0.5,
        coverage_score=0.5,
        source_diversity_score=0.5,
        contradiction_rate=0.0,
        needs_more_research=False,
        critic_notes="",
    )

    asyncio.run(run_fact_checking(state))
    assert state.converged is False, "fact-checking must not manufacture convergence"


# ---------------------------------------------------------------------------
# Cost accounting dropped two agents
# ---------------------------------------------------------------------------
def test_analyst_and_fact_check_outputs_carry_cost():
    """
    Both agents unpacked `cost` from the LLM call and threw it away, so the
    per-report total omitted the two agents that fan out one call per
    sub-question / per flagged claim — i.e. most of the calls.
    """
    from agents.schemas import AnalystAgentOutput, ClaimVerdict, FactCheckResult

    assert "cost_usd" in AnalystAgentOutput.model_fields
    assert "cost_usd" in FactCheckResult.model_fields

    analyst = AnalystAgentOutput(
        sub_question="q",
        key_claims=[],
        contradictions_found=0,
        avg_confidence=0.0,
        cost_usd=0.25,
    )
    fc = FactCheckResult(
        claim_text="c",
        verdict=ClaimVerdict.VERIFIED,
        evidence="e",
        source_urls=[],
        confidence=ConfidenceLevel.HIGH,
        cost_usd=0.5,
    )
    assert analyst.cost_usd + fc.cost_usd == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# OpenAI parameter drift
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-4o", "max_tokens"),
        ("gpt-4o-mini-2024-07-18", "max_tokens"),
        ("o1", "max_completion_tokens"),
        ("o3-mini", "max_completion_tokens"),
        ("o4-mini-2025-04-16", "max_completion_tokens"),
        ("gpt-5", "max_completion_tokens"),
        ("gpt-5.1-mini", "max_completion_tokens"),
        ("llama-3.3-70b-versatile", "max_tokens"),
        ("gemini-1.5-flash", "max_tokens"),
    ],
)
def test_reasoning_models_get_max_completion_tokens(model, expected):
    assert _max_tokens_param_for(model) == expected


def test_cost_table_prefers_the_longest_prefix():
    """
    `gpt-4o-mini-2024-07-18` prefix-matches both `gpt-4o-mini` and `gpt-4o`,
    which is a 17x price difference. Correctness used to depend on dict
    insertion order.
    """
    assert compute_cost("gpt-4o-mini-2024-07-18", 1_000_000, 0) == pytest.approx(0.15)
    assert compute_cost("gpt-4o-2024-11-20", 1_000_000, 0) == pytest.approx(2.50)


# ---------------------------------------------------------------------------
# JSON extraction from chatty models
# ---------------------------------------------------------------------------
class _Tiny(BaseModel):
    a: int


@pytest.mark.parametrize(
    "reply",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        '```\n{"a": 1}\n```',
        'Here is the JSON you asked for:\n{"a": 1}',
        '{"a": 1}\n\nLet me know if you need anything else!',
        'Sure!\n```json\n{"a": 1}\n```\nThat covers the schema.',
    ],
)
def test_extract_json_survives_model_chatter(reply):
    assert _Tiny.model_validate(extract_json(reply)).a == 1


def test_extract_json_handles_a_nested_code_fence():
    """
    The old `text.split("```")[1]` took the *first* fenced block. A report whose
    body legitimately contains a fenced snippet lost everything after it.
    """
    reply = '{"a": 1, "note": "use ```py\\nprint()\\n``` for that"}'
    assert extract_json(reply)["a"] == 1


def test_extract_json_raises_when_there_is_no_json():
    with pytest.raises(ValueError, match="no JSON value"):
        extract_json("I could not complete that request.")

    with pytest.raises(ValueError, match="empty response"):
        extract_json("")


# ---------------------------------------------------------------------------
# Tavily relevance scores
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [(0.8, 0.8), (None, 0.5), ("0.4", 0.4), (1.7, 1.0), (-2, 0.0), ("nope", 0.5)],
)
def test_relevance_score_is_always_in_range(raw, expected):
    """
    SearchResult constrains relevance_score to 0..1. `r.get("score", 0.5)` keeps
    a present-but-null value, and None fails validation — killing the whole
    search over one odd result.
    """
    score = _clamp_score(raw)
    assert score == pytest.approx(expected)
    SearchResult(url="u", title="t", snippet="s", relevance_score=score)


# ---------------------------------------------------------------------------
# Claim confidence — the triangulation rule the report is built on
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("supporting", "contradicting", "expected"),
    [
        (3, 0, ConfidenceLevel.HIGH),
        (2, 0, ConfidenceLevel.MEDIUM),
        (1, 0, ConfidenceLevel.LOW),
        (0, 0, ConfidenceLevel.INCONCLUSIVE),
        (5, 1, ConfidenceLevel.CONTESTED),  # any contradiction wins
    ],
)
def test_confidence_assignment(supporting, contradicting, expected):
    from agents.analyst_agent import _assign_confidence

    assert _assign_confidence(supporting, contradicting) is expected


def test_claim_round_trips_through_state_serialisation():
    """
    LangGraph serialises state to a dict at every node boundary, so anything the
    graph carries has to survive model_dump() -> ResearchState(**d).
    """
    state = ResearchState(query="q" * 12)
    src = _source("https://example.com/x")
    state.all_sources[src.url] = src
    state.critic_output = CriticAgentOutput(
        flagged_claims=[],
        approved_claims=[
            Claim(
                text="t",
                source_urls=[src.url],
                confidence=ConfidenceLevel.HIGH,
                supporting_sources=3,
            )
        ],
        overall_quality_score=0.9,
        coverage_score=0.9,
        source_diversity_score=0.9,
        contradiction_rate=0.0,
        needs_more_research=False,
        critic_notes="",
    )

    restored = ResearchState(**state.model_dump())
    assert restored.all_sources[src.url].url == src.url
    assert restored.critic_output.approved_claims[0].text == "t"


# ---------------------------------------------------------------------------
# Writer output budget
# ---------------------------------------------------------------------------
def test_writer_cap_is_large_enough_for_a_whole_report():
    """
    The Writer's cap was 4096 tokens. A general report -- executive summary,
    4-6 key findings, 3-5 detailed sections, confidence assessment, limitations
    -- does not fit, and a live run hit the cap mid-sentence. Because the
    response is JSON, truncation loses the *entire* report rather than the tail
    of it, and it presents as "malformed JSON" rather than "ran out of room".

    The retry must get more room than the attempt that overflowed: a truncated
    document cannot be reproduced in the space that truncated it.
    """
    from agents.writer_agent import WRITER_MAX_TOKENS, WRITER_RETRY_MAX_TOKENS

    assert WRITER_MAX_TOKENS >= 12_000
    assert WRITER_RETRY_MAX_TOKENS > WRITER_MAX_TOKENS


def test_truncated_json_is_not_mistaken_for_malformed_json():
    """
    Truncation and malformation need opposite responses -- rewrite versus
    repair -- so extract_json must reject a cut-off document rather than
    returning some complete inner fragment it happens to contain.
    """
    truncated = (
        '{"title": "T", "key_findings": ["a", "b"], '
        '"detailed_sections": {"S": "text that stops mid-sen'
    )
    with pytest.raises(ValueError):
        extract_json(truncated, expect=dict)

    # The inner array is complete and would satisfy a naive scan.
    assert extract_json(truncated) == ["a", "b"]


# ---------------------------------------------------------------------------
# Three of four quality scores were the model's opinion, and one shipped wrong
# ---------------------------------------------------------------------------
def _claim(text: str, urls: list[str], contradicting: int = 0) -> Claim:
    return Claim(
        text=text,
        source_urls=urls,
        confidence=ConfidenceLevel.MEDIUM,
        supporting_sources=1,
        contradicting_sources=contradicting,
    )


def test_contradiction_rate_is_counted_from_the_claims():
    """
    The number the demo ships is 0.12, against a run whose own records show no
    contested claim and an empty contradiction map. It was the Critic LLM's
    estimate of a quantity that is a division.
    """
    from agents.critic_agent import contradiction_rate

    assert contradiction_rate([]) == 0.0
    none_contested = [_claim(f"c{i}", [f"https://a.example/{i}"]) for i in range(5)]
    assert contradiction_rate(none_contested) == 0.0

    mixed = [
        *none_contested,
        _claim("contested", ["https://b.example/1"], contradicting=2),
    ]
    assert contradiction_rate(mixed) == pytest.approx(1 / 6)


def test_source_diversity_is_concentration_not_a_unique_url_ratio():
    """
    The first version of this scored distinct domains over distinct URLs. That
    is wrong in the one direction a quality score must never err: it gives a
    single blog post 1.00, and every extra page from an already-cited site can
    only lower it, so one source outranked twenty across two sites.

    This repo had already measured which definition tracks reality -- see
    eval_sop/results/summary.json, n=12 real Critic calls: unique_ratio sits
    0.351 away from the Critic's own mean, entropy_norm 0.149.
    """
    from agents.critic_agent import source_diversity

    # Ten pages, one publisher: no triangulation at all.
    one_site = [_claim(f"c{i}", [f"https://a.example/{i}"]) for i in range(10)]
    assert source_diversity(one_site) == pytest.approx(0.0)

    # Ten publishers: as spread as ten citations can be.
    ten_sites = [_claim(f"c{i}", [f"https://s{i}.example/x"]) for i in range(10)]
    assert source_diversity(ten_sites) == pytest.approx(1.0)

    # And the ordering the old definition inverted: twenty pages across two
    # sites must beat one page from one site, not lose to it 0.1 against 1.0.
    two_sites = [
        _claim(f"c{i}", [f"https://{'a' if i % 2 else 'b'}.example/{i}"])
        for i in range(20)
    ]
    lone_post = [_claim("only", ["https://a.example/1"])]
    assert source_diversity(two_sites) > source_diversity(lone_post)
    assert source_diversity(lone_post) == pytest.approx(0.0), (
        "one source is not triangulation, whatever the ratio says"
    )


def test_one_page_cited_twice_is_not_two_sources():
    """Two claims leaning on the same page is the weakest evidence there is."""
    from agents.critic_agent import source_diversity

    assert source_diversity(
        [_claim("a", ["https://a.example/1"]), _claim("b", ["https://a.example/1"])]
    ) == pytest.approx(0.0)


def test_www_and_a_port_are_not_separate_publishers():
    """
    Counting metr.org, www.metr.org and metr.org:8080 as three hosts inflates
    diversity. The port went unstripped in the first version of this.
    """
    from agents.critic_agent import _domain_of, source_diversity

    assert _domain_of("https://www.metr.org/x") == "metr.org"
    assert _domain_of("https://metr.org:8080/x") == "metr.org"

    same_host = [
        _claim("a", ["https://metr.org/study"]),
        _claim("b", ["https://www.metr.org/other"]),
        _claim("c", ["https://metr.org:8080/third"]),
    ]
    assert source_diversity(same_host) == pytest.approx(0.0)


def test_a_claim_with_no_usable_url_is_dropped_not_counted_as_a_publisher():
    """
    Claims arrive from a model, so source_urls can be empty or junk. A hostless
    entry must not become a nameless publisher -- that would read as a second
    site and raise the score.
    """
    from agents.critic_agent import source_diversity

    assert source_diversity([_claim("a", [])]) == 0.0
    assert source_diversity([_claim("a", ["", "   "])]) == 0.0
    assert source_diversity([_claim("a", ["not a url at all"])]) == 0.0

    # Two pages from one site, plus one junk entry. If the junk counted as its
    # own domain this would be a three-citation two-domain spread (~0.58);
    # dropped, it is two citations from one publisher (0.0).
    with_junk = [
        _claim("a", ["https://a.example/1"]),
        _claim("b", ["https://a.example/2"]),
        _claim("c", ["not a url"]),
    ]
    assert source_diversity(with_junk) == pytest.approx(0.0), (
        "junk must be dropped from the count, not counted as a nameless domain"
    )


def test_a_duplicate_claim_contributes_its_evidence_instead_of_being_dropped():
    """
    `collected_claims()` dedupes by exact text. It used to keep the first copy
    and discard the rest, which threw away their `source_urls` and
    `contradicting_sources` -- both inputs to published scores.

    Two analysts finding the same sentence on two different publishers is the
    best corroboration this pipeline produces, and first-wins published it as
    `source_diversity_score` 0.0, "all one site". A claim one analyst found
    three contradicting sources for counted as uncontested, because the clean
    copy arrived first.
    """
    from agents.schemas import AnalystAgentOutput

    text = "AI assistants changed developer throughput"
    first = Claim(
        text=text,
        source_urls=["https://one.example/a"],
        confidence=ConfidenceLevel.MEDIUM,
        supporting_sources=1,
    )
    second = Claim(
        text=text,
        source_urls=["https://two.example/b"],
        confidence=ConfidenceLevel.MEDIUM,
        supporting_sources=2,
        contradicting_sources=3,
    )

    state = ResearchState(query="Does this question look long enough?")
    state.analyst_outputs = [
        AnalystAgentOutput(
            sub_question="q1",
            key_claims=[first],
            contradictions_found=0,
            avg_confidence=0.5,
        ),
        AnalystAgentOutput(
            sub_question="q2",
            key_claims=[second],
            contradictions_found=3,
            avg_confidence=0.5,
        ),
    ]

    from agents.critic_agent import contradiction_rate, source_diversity

    kept = state.collected_claims()
    assert len(kept) == 1, "same text is still one claim"
    assert kept[0].source_urls == ["https://one.example/a", "https://two.example/b"]
    assert kept[0].contradicting_sources == 3, "the contested copy must not vanish"
    assert kept[0].supporting_sources == 2, "max, not the first-seen value"

    assert source_diversity(kept) == pytest.approx(1.0), (
        "two publishers corroborating one claim is not one publisher"
    )
    assert contradiction_rate(kept) == pytest.approx(1.0), "that claim IS contested"

    # A getter that edits the state it reads is a trap for the second caller.
    assert state.collected_claims()[0].source_urls == kept[0].source_urls
    assert state.analyst_outputs[0].key_claims[0].source_urls == [
        "https://one.example/a"
    ]


def test_the_product_and_the_eval_harness_agree_on_diversity():
    """
    eval_sop/score.py grades the product's diversity against
    eval_sop/quality_metrics.entropy_norm. If the two drift apart, the harness
    silently starts grading a different quantity than the product reports.
    """
    from agents.critic_agent import source_diversity
    from eval_sop.quality_metrics import domain_diversity

    cases = [
        [_claim("a", ["https://a.example/1", "https://b.example/2"])],
        [_claim(f"c{i}", [f"https://s{i % 3}.example/{i}"]) for i in range(9)],
        [_claim(f"c{i}", [f"https://one.example/{i}"]) for i in range(4)],
        [
            _claim("a", ["https://a.example/1"]),
            _claim("b", ["https://www.a.example/2", "https://b.example/3"]),
        ],
    ]
    for claims in cases:
        harness = domain_diversity(
            [{"source_urls": list(c.source_urls)} for c in claims]
        )
        assert source_diversity(claims) == pytest.approx(harness["entropy_norm"]), (
            f"product and harness disagree on {[c.source_urls for c in claims]}"
        )


def test_the_published_schema_version_moves_when_a_score_changes_source():
    """
    `QualityReport.schema_version` is the only thing on the wire that tells a
    consumer whether these scores were counted or guessed -- an opinion and a
    measurement are both just a float. The commit that made three of them
    counted left this at "1.0", and the hosted page, which replays a recording
    from the older era, spent a day telling every visitor that four
    self-reported numbers had been counted in code.

    Pinned from both ends on purpose. The version alone cannot notice a
    semantic change, and the marker alone cannot notice a stale version, so
    this asserts the pair: 2.0 means the model's own four answers are still
    carried beside the counted ones. Reverting either half fails here.
    """
    from agents.schemas import CriticAgentOutput, QualityReport

    assert QualityReport.model_fields["schema_version"].default == "2.0"

    # The marker of the 2.0 era: the model's answers kept beside the counts.
    for field in (
        "model_reported_overall_quality_score",
        "model_reported_source_diversity_score",
        "model_reported_contradiction_rate",
        "model_reported_needs_more_research",
    ):
        assert field in CriticAgentOutput.model_fields, (
            f"{field} is gone, so the scores are self-reported again -- "
            "schema_version must go back below 2.0 or the UI will over-claim"
        )

    # Coverage has no twin, because it never stopped being the model's.
    assert "model_reported_coverage_score" not in CriticAgentOutput.model_fields


def test_overall_quality_is_the_average_the_prompt_promises():
    """The prompt calls it a weighted average and names no weights."""
    from agents.critic_agent import overall_quality

    assert overall_quality(0.8, 0.4) == pytest.approx(0.6)
    assert overall_quality(1.0, 1.0) == pytest.approx(1.0)
    assert overall_quality(0.0, 0.0) == pytest.approx(0.0)


def test_the_thresholds_nothing_read_now_decide_the_round():
    """
    COVERAGE_THRESHOLD and QUALITY_THRESHOLD sat at the top of critic_agent.py
    from the first commit, carrying the exact values the prompt states, and
    were read by nothing. The rule existed twice: as code that never ran, and
    as English a model was asked to apply to itself.
    """
    from agents.critic_agent import (
        COVERAGE_THRESHOLD,
        QUALITY_THRESHOLD,
        needs_more_research,
    )

    # Pinned to the literal numbers, not to the constants. Parameterising the
    # assertions by the constants themselves -- which is how this test was
    # first written -- leaves it green if someone sets them to 0.95/0.90, the
    # single drift it exists to catch.
    assert COVERAGE_THRESHOLD == 0.70
    assert QUALITY_THRESHOLD == 0.65

    assert needs_more_research(0.69, 1.0) is True
    assert needs_more_research(1.0, 0.64) is True
    assert needs_more_research(0.70, 0.65) is False
    assert needs_more_research(1.0, 1.0) is False


def test_the_prompt_still_states_the_rule_the_code_applies():
    """
    Now that both copies of the rule exist -- the constants and the prompt
    text -- they can drift apart, and a prompt that states a bar the code does
    not apply is how this whole defect started.
    """
    import inspect

    from agents.critic_agent import (
        COVERAGE_THRESHOLD,
        QUALITY_THRESHOLD,
        run_critic_agent,
    )

    source = inspect.getsource(run_critic_agent)
    prompt_rule = "needs_more_research: true if coverage_score < "
    assert prompt_rule in source, "the prompt no longer states the rule at all"
    assert f"{prompt_rule}{COVERAGE_THRESHOLD:.2f}" in source
    assert f"overall_quality_score < {QUALITY_THRESHOLD:.2f}" in source


def _run_critic_with(
    monkeypatch,
    model_scores: dict,
    claims: list[Claim],
    max_rounds: int = 2,
    current_round: int = 0,
):
    """Drive the real Critic node with a stubbed model and fixed claims."""
    import asyncio
    import json as _json

    from agents import llm_client
    from agents.schemas import AnalystAgentOutput

    async def fake_call_llm(*, system, user, agent_name="unknown", **_):
        return _json.dumps(model_scores), 10, 10, 0.0

    monkeypatch.setattr(llm_client, "call_llm", fake_call_llm)

    from agents.critic_agent import run_critic_agent

    state = ResearchState(
        query="Does this question look long enough?", max_rounds=max_rounds
    )
    state.current_round = current_round
    state.analyst_outputs = [
        AnalystAgentOutput(
            sub_question="sq",
            key_claims=claims,
            contradictions_found=0,
            avg_confidence=0.5,
        )
    ]
    return asyncio.run(run_critic_agent(state))


def test_the_model_cannot_report_a_score_the_code_can_count(monkeypatch):
    """
    The centrepiece. The model is given every chance to be believed: it reports
    a flattering diversity, a non-zero contradiction rate and a high overall,
    against claims that are all from one domain with nothing contested. What
    reaches the report must be the counted values, not the reported ones.
    """
    claims = [_claim(f"c{i}", [f"https://one.example/{i}"]) for i in range(4)]
    state = _run_critic_with(
        monkeypatch,
        {
            "flagged_claims": [],
            "overall_quality_score": 0.95,
            "coverage_score": 0.80,
            "source_diversity_score": 0.90,
            "contradiction_rate": 0.12,
            "needs_more_research": False,
            "critic_notes": "looks great to me",
        },
        claims,
    )

    out = state.critic_output
    assert out is not None
    # Counted: nothing contested, four pages on one host.
    assert out.contradiction_rate == 0.0, "the 0.12 the demo ships is not a count"
    assert out.source_diversity_score == pytest.approx(0.0), (
        "four pages from one publisher is not diverse research"
    )
    # Coverage is the one judgment call, so it is still the model's.
    assert out.coverage_score == pytest.approx(0.80)
    # Overall follows from the two above, not from the model's 0.95.
    assert out.overall_quality_score == pytest.approx((0.80 + 0.0) / 2)
    # And the model's own answers are kept, or eval_sop/score.py would be left
    # comparing a measurement with itself.
    assert out.model_reported_contradiction_rate == pytest.approx(0.12)
    assert out.model_reported_source_diversity_score == pytest.approx(0.90)
    assert out.model_reported_overall_quality_score == pytest.approx(0.95)
    assert out.model_reported_needs_more_research is False


def test_a_dead_critic_still_counts_what_needs_no_critic(monkeypatch):
    """
    When the Critic LLM fails the pipeline proceeds, and it used to proceed
    reporting four invented numbers (0.6/0.6/0.6/0.0). Diversity and the
    contradiction rate need no model at all, so a failure is no excuse for
    inventing them.
    """
    import asyncio

    from agents import llm_client
    from agents.critic_agent import run_critic_agent
    from agents.schemas import AnalystAgentOutput

    async def boom(*, system, user, agent_name="unknown", **_):
        raise RuntimeError("provider down")

    monkeypatch.setattr(llm_client, "call_llm", boom)

    claims = [
        _claim("a", ["https://one.example/1"]),
        _claim("b", ["https://two.example/1"], contradicting=1),
    ]
    state = ResearchState(query="Does this question look long enough?")
    state.analyst_outputs = [
        AnalystAgentOutput(
            sub_question="sq",
            key_claims=claims,
            contradictions_found=1,
            avg_confidence=0.5,
        )
    ]
    asyncio.run(run_critic_agent(state))

    out = state.critic_output
    assert out is not None
    assert out.source_diversity_score == pytest.approx(1.0), "two pages, two hosts"
    assert out.contradiction_rate == pytest.approx(0.5), "one of two contested"
    assert state.converged is False
    # The placeholder must announce itself rather than pass as a measurement.
    assert "placeholder" in out.critic_notes


# ---------------------------------------------------------------------------
# converged: a fact about the research, not about the round budget
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("one_host", "current_round", "max_rounds", "expected_converged"),
    [
        (False, 0, 3, True),  # bar met, rounds to spare
        (False, 2, 3, True),  # bar met on the last round
        (True, 0, 3, False),  # bar UNMET with a round left and nothing flagged
        (True, 2, 3, False),  # bar unmet, no round left
    ],
)
def test_converged_reports_whether_the_counted_bar_was_met(
    monkeypatch, one_host, current_round, max_rounds, expected_converged
):
    """
    The value the Writer publishes as QualityReport.converged. It was once set
    to True unconditionally in the Fact-Checker; then it carried a `rounds_left`
    term, which made the third case below read True -- a run that failed its own
    counted bar on round 1, had nothing flagged to re-research, and went
    straight to the Writer announcing that it converged.

    This test used to re-implement the formula in its own body and assert
    against its own arithmetic. It imported nothing, so it could not fail on any
    change to critic_agent.py, and its pinned cases included the bug. It now
    drives the real Critic node: the model is told to be satisfied in every
    case, so only the counted bar can move the answer.
    """
    # Diversity is counted from the claims, so the hosts decide the bar.
    urls = (
        [f"https://one.example/{i}" for i in range(4)]
        if one_host
        else [f"https://s{i}.example/x" for i in range(4)]
    )
    claims = [_claim(f"c{i}", [u]) for i, u in enumerate(urls)]

    state = _run_critic_with(
        monkeypatch,
        {
            "flagged_claims": [],
            "overall_quality_score": 0.95,
            "coverage_score": 0.80,
            "source_diversity_score": 0.90,
            "contradiction_rate": 0.0,
            "needs_more_research": False,
            "critic_notes": "satisfied",
        },
        claims,
        max_rounds=max_rounds,
        current_round=current_round,
    )

    assert state.critic_output is not None
    bar_met = not needs_more_research(
        state.critic_output.coverage_score,
        state.critic_output.overall_quality_score,
    )
    assert bar_met is expected_converged, "test setup no longer moves the bar"
    assert state.converged is expected_converged


def test_convergence_follows_the_counted_rule_not_the_models_word(monkeypatch):
    """
    `converged` is a headline row in the report. If the model is allowed to
    declare convergence while the counted rule says the bar is unmet, the
    report states a quality claim nothing measured -- the same defect as the
    scores themselves, one field further on.

    Here the model says it is satisfied, coverage is high, but four pages from
    one host put the counted overall under the bar, and there is no round left
    to fix it. That is the definition of not converging.
    """
    claims = [_claim(f"c{i}", [f"https://one.example/{i}"]) for i in range(4)]
    state = _run_critic_with(
        monkeypatch,
        {
            "flagged_claims": [],
            "overall_quality_score": 0.95,
            "coverage_score": 0.80,
            "source_diversity_score": 0.90,
            "contradiction_rate": 0.0,
            "needs_more_research": False,
            "critic_notes": "satisfied",
        },
        claims,
        max_rounds=1,
    )

    assert state.critic_output is not None
    assert state.critic_output.overall_quality_score < 0.65
    assert state.converged is False, (
        "the counted bar was unmet and no round remained, so this is not convergence"
    )
