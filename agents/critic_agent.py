"""
Critic Agent — the quality gate before the Writer.

Reviews ALL Analyst findings:
- Flags unsupported or low-confidence claims
- Detects coverage gaps
- Scores source diversity
- Decides whether another research round is needed
- Generates targeted re-search queries for flagged claims
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence
from urllib.parse import urlparse

import structlog
from pydantic import BaseModel

from agents.llm_client import REASON_MODEL, call_llm_structured
from agents.schemas import (
    AgentActivityEntry,
    AgentStatus,
    Claim,
    CriticAgentOutput,
    FlaggedClaim,
    ResearchState,
)

log = structlog.get_logger(__name__)

# Thresholds
COVERAGE_THRESHOLD = 0.70  # below this → needs more research
QUALITY_THRESHOLD = 0.65  # below this → flag for re-research
MAX_FLAGGED_PER_ROUND = 5  # cap how many claims we re-research per round


def _domain_of(url: str) -> str:
    """
    The comparable host of a URL: lowercased, no port, and `www.` is not a
    domain of its own.

    Deliberately identical to `eval_sop.quality_metrics.domain`, which uses
    `.hostname` (the port is not part of a publisher's identity -- counting
    a.example:8080 and a.example as two sites would inflate diversity).
    `test_the_product_and_the_eval_harness_agree_on_diversity` pins the two
    together, because a score the harness grades has to be the same score.
    """
    host = (urlparse(url.strip()).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def contradiction_rate(claims: Sequence[Claim]) -> float:
    """
    The fraction of claims the Analyst found contradicting evidence for.

    The Critic prompt asks the model for this number. It is a count, over data
    every Claim already carries, so nothing is asked of a model here.
    """
    if not claims:
        return 0.0
    contested = sum(1 for c in claims if c.contradicting_sources > 0)
    return contested / len(claims)


def source_diversity(claims: Sequence[Claim]) -> float:
    """
    How concentrated the evidence is, as normalised Shannon entropy over the
    domains of every claim citation: 0.0 = all one site, 1.0 = every citation
    a different site.

    This is `entropy_norm` from `eval_sop/quality_metrics.py`, and the choice
    between it and that module's other candidate is settled by this repo's own
    recorded measurements (`eval_sop/results/summary.json`, n=12 real Critic
    calls), not by taste:

        definition      mean computed   vs the model's 0.515
        unique_ratio    0.866           mae 0.351
        entropy_norm    0.548           mae 0.149

    `unique_ratio` -- distinct domains over distinct URLs -- was written here
    first and was wrong in the one direction a quality score must never err:
    it scores a single blog post 1.00, and is monotonically punished for
    gathering more evidence, so one page from one site outranked twenty pages
    across two. Entropy has neither property; one citation scores 0.0, because
    one source is not triangulation.

    A citation whose URL has no host is dropped rather than counted as a
    nameless domain (which is what the eval harness does with it); the harness
    never sees one, since it reads committed runs, but claims arrive from a
    model and this does.
    """
    domains = [
        d
        for claim in claims
        for raw in claim.source_urls
        if raw.strip() and (d := _domain_of(raw))
    ]
    n = len(domains)
    if n < 2:
        # One citation is not diversity, and zero is not either. unique_ratio
        # called both of these 1.0 and 0.0 respectively -- a discontinuity
        # from best to worst score across a single citation.
        return 0.0
    counts = Counter(domains)
    entropy = -sum((k / n) * math.log(k / n) for k in counts.values())
    # `+ 0.0` normalises negative zero. With every citation on one host the sum
    # is 0.0 and negating it gives -0.0, which satisfies `ge=0.0` and reaches
    # the UI and the JSON as "-0.0" -- a published quality score with a minus
    # sign in front of it.
    return entropy / math.log(n) + 0.0


def overall_quality(coverage: float, diversity: float) -> float:
    """
    The prompt calls this a "weighted average of coverage and source
    diversity" and names no weights, so they are equal. Stating that here
    makes it checkable; leaving it to the model made it unknowable.
    """
    return (coverage + diversity) / 2


def needs_more_research(coverage: float, overall: float) -> bool:
    """
    The re-research rule, exactly as the Critic prompt states it.

    COVERAGE_THRESHOLD and QUALITY_THRESHOLD have sat at the top of this file
    since the repo's first commit (ef66b06), holding the exact two numbers the
    Critic prompt states, and nothing ever read them -- no branch compared
    against them, so there was no dead code, just two constants that recorded
    the rule while the prompt was left to apply it. This function is the first
    thing to use them.
    """
    return coverage < COVERAGE_THRESHOLD or overall < QUALITY_THRESHOLD


class CriticStructuredOutput(BaseModel):
    flagged_claims: list[dict]
    overall_quality_score: float
    coverage_score: float
    source_diversity_score: float
    contradiction_rate: float
    needs_more_research: bool
    critic_notes: str


async def run_critic_agent(state: ResearchState) -> ResearchState:
    """
    LangGraph node: Review all analyst findings and decide if more research is needed.
    This node is the trigger point for the self-improving loop.
    """
    log.info("critic_agent_start", job_id=state.job_id, round=state.current_round)

    state.activity_log.append(
        AgentActivityEntry(
            agent_name="Critic Agent",
            status=AgentStatus.RUNNING,
            message="Reviewing all analyst findings for quality and coverage...",
        )
    )

    # Aggregate all claims across sub-questions
    # Includes claims approved in earlier rounds (carried_claims), not just
    # this round's analyst output.
    all_claims: list[Claim] = state.collected_claims()

    if not all_claims:
        log.warning("critic_no_claims", job_id=state.job_id)
        critic_output = CriticAgentOutput(
            flagged_claims=[],
            approved_claims=[],
            # Through the same helpers as every other path, so this stays a
            # count of nothing rather than a hardcoded zero that only happens
            # to agree with one.
            overall_quality_score=overall_quality(0.0, source_diversity([])),
            coverage_score=0.0,
            source_diversity_score=source_diversity([]),
            contradiction_rate=contradiction_rate([]),
            needs_more_research=False,
            critic_notes="No claims found to review — research pipeline produced no output.",
        )
        state.critic_output = critic_output
        # An agent that announced RUNNING has to announce an outcome, or the UI
        # feed shows it spinning forever while the pipeline moves on without it.
        state.activity_log.append(
            AgentActivityEntry(
                agent_name="Critic Agent",
                status=AgentStatus.COMPLETED,
                message="No claims were extracted — nothing to review.",
            )
        )
        return state

    # Build claims summary for the LLM
    claims_text = ""
    for i, claim in enumerate(all_claims, 1):
        claims_text += (
            f"\n[{i}] CLAIM: {claim.text}\n"
            f"    Sources: {len(claim.source_urls)} | Confidence: {claim.confidence.value} | "
            f"Supporting: {claim.supporting_sources} | Contradicting: {claim.contradicting_sources}\n"
        )
        if claim.contradiction_detail:
            claims_text += f"    Contradiction: {claim.contradiction_detail}\n"

    sub_questions_text = "\n".join(f"- {q}" for q in state.sub_questions)

    system = """You are a senior research critic. Your job is to review research findings and 
determine whether they meet publication quality standards.

For each flagged claim, provide:
- The exact claim text
- The reason it is flagged (unsupported, single source, contradicted, vague)
- A targeted re-search query to find better evidence

Scoring guidelines:
- coverage_score: What fraction of the sub-questions are well-answered? (0.0-1.0)
- source_diversity_score: How varied are the source domains? High = many different domains. (0.0-1.0)  
- overall_quality_score: Weighted average of coverage and source diversity (0.0-1.0)
- contradiction_rate: What fraction of claims have contradictions? (0.0-1.0)
- needs_more_research: true if coverage_score < 0.70 OR overall_quality_score < 0.65

Return ONLY valid JSON matching the schema."""

    user = f"""Research query: {state.query}
Report mode: {state.report_mode.value}
Research round: {state.current_round + 1} of {state.max_rounds}

Sub-questions that should be covered:
{sub_questions_text}

All extracted claims ({len(all_claims)} total):
{claims_text}

Review these findings and:
1. Flag claims that are LOW confidence, CONTESTED, or INCONCLUSIVE (max {MAX_FLAGGED_PER_ROUND} flags)
2. Score the overall research quality
3. Decide if another research round is warranted"""

    t0 = time.perf_counter()
    try:
        result, inp, out, cost = await call_llm_structured(
            system=system,
            user=user,
            output_schema=CriticStructuredOutput,
            model=REASON_MODEL,
            max_tokens=2048,
            agent_name="critic",
            token_budget_remaining=state.token_budget - state.tokens_used_total,
        )
    except Exception as e:
        log.error("critic_llm_failed", error=str(e))
        # Fail open — approve everything, don't block the pipeline. But the
        # quality gate never actually ran, so this is explicitly not convergence:
        # the report must not claim a bar it was never measured against.
        state.converged = False
        # Two of these four are counts, and a dead Critic does not stop the
        # pipeline from counting: diversity and the contradiction rate are
        # measured here exactly as they are on the success path. Coverage is
        # the judgment call, so it has no honest value when the judge never
        # ran -- it stays a declared placeholder, and the note says so rather
        # than letting 0.6 read as a measurement.
        fallback_coverage = 0.6
        fallback_diversity = source_diversity(all_claims)
        state.critic_output = CriticAgentOutput(
            flagged_claims=[],
            approved_claims=all_claims,
            overall_quality_score=overall_quality(
                fallback_coverage, fallback_diversity
            ),
            coverage_score=fallback_coverage,
            source_diversity_score=fallback_diversity,
            contradiction_rate=contradiction_rate(all_claims),
            needs_more_research=False,
            critic_notes=(
                f"Critic failed: {str(e)[:200]}. Proceeding with available "
                f"research. Source diversity and contradiction rate are still "
                f"counted from the claims. Coverage of {fallback_coverage} is a "
                f"placeholder, not a measurement, because the Critic never ran "
                f"-- and the overall score is an average of that placeholder, "
                f"so it is not a measurement either."
            ),
        )
        return state

    duration = time.perf_counter() - t0

    # Parse flagged claims
    flagged: list[FlaggedClaim] = []
    flagged_texts = set()
    for raw in result.flagged_claims[:MAX_FLAGGED_PER_ROUND]:
        try:
            fc = FlaggedClaim(
                claim_text=str(raw.get("claim_text", raw.get("text", ""))),
                reason=str(raw.get("reason", "")),
                sub_question=str(
                    raw.get(
                        "sub_question",
                        state.sub_questions[0] if state.sub_questions else "",
                    )
                ),
                re_search_query=str(
                    raw.get("re_search_query", raw.get("suggested_search", ""))
                ),
            )
            # A flag with no claim text or no search query is unusable: it
            # becomes an empty sub-question for the next round and an empty
            # Tavily query for the Fact-Checker. Observed live when the model
            # spelled the keys differently.
            if not fc.claim_text.strip() or not fc.re_search_query.strip():
                log.warning(
                    "critic_flag_incomplete",
                    claim_text=fc.claim_text[:80],
                    re_search_query=fc.re_search_query[:80],
                )
                continue
            if fc.claim_text not in flagged_texts:
                flagged.append(fc)
                flagged_texts.add(fc.claim_text)
        except Exception as exc:
            log.warning("critic_flag_discarded", error=str(exc), raw=str(raw)[:200])
            continue

    # Approved = all claims minus those that appear in flagged set
    approved = [c for c in all_claims if c.text not in flagged_texts]

    # ---- The model talks; the code decides. ------------------------------
    # Of the four scores the prompt asks the Critic for, three are arithmetic
    # over data the pipeline already holds, and the fourth -- coverage -- is
    # the only one that needs a reader's judgment. So three are counted here
    # and the model's answers are kept only to be logged beside them.
    #
    # This is not hypothetical tidying. The run committed as the demo reports a
    # contradiction_rate of 0.12 while shipping an empty contradiction map and
    # no claim marked contested. Being exact about how far that goes, since the
    # point of this code is that inferences must not be published as
    # measurements: the artifact does not store per-claim contradicting_sources,
    # so 0.12 cannot be recomputed from it and "the real figure is 0.00" would
    # be an inference. What is measured is next door --
    # eval_sop/results/summary.json records
    # calls_reporting_contradictions_when_none_flagged_in_data: 3 of 12.
    coverage = result.coverage_score
    computed_contradiction = contradiction_rate(all_claims)
    computed_diversity = source_diversity(all_claims)
    computed_overall = overall_quality(coverage, computed_diversity)

    if (
        abs(computed_contradiction - result.contradiction_rate) > 0.01
        or abs(computed_diversity - result.source_diversity_score) > 0.01
        or abs(computed_overall - result.overall_quality_score) > 0.01
    ):
        log.info(
            "critic_scores_recomputed",
            job_id=state.job_id,
            model_contradiction=result.contradiction_rate,
            counted_contradiction=computed_contradiction,
            model_diversity=result.source_diversity_score,
            counted_diversity=computed_diversity,
            model_overall=result.overall_quality_score,
            counted_overall=computed_overall,
        )

    # Enforce max rounds — don't loop forever
    rounds_left = state.current_round < state.max_rounds - 1
    wants_more = needs_more_research(coverage, computed_overall)
    needs_more = wants_more and rounds_left and len(flagged) > 0

    # Converged = the quality bar was met, as opposed to the loop running out of
    # rounds with it unmet. Note this deliberately does NOT carry the
    # `len(flagged) > 0` guard that `needs_more` does: whether the bar was met
    # is a fact about the research, not about whether anything was actionable.
    # A run can fail the bar with nothing flagged to re-research, and that is
    # still not convergence -- it is a run that had no way to improve itself.
    #
    # Expect this to read False far more often than it used to. On the 12
    # recorded Critic calls in eval_sop/results/, `needs_more_research` came
    # back False every time, so `converged` was True every time -- including on
    # the 8 where coverage was under COVERAGE_THRESHOLD. The model was
    # declaring a bar met that its own coverage number failed.
    #
    # Only this node can tell the two apart:
    # `needs_more` above has already had the round check ANDed into it, so by the
    # time any later node sees it the distinction is gone. That is why converged
    # used to be hardcoded True in the Fact-Checker and the "max rounds reached"
    # note in the Writer was unreachable.
    # `not wants_more`, with no round term. Whether the counted bar was met is a
    # fact about the research; how many rounds were left is a fact about the
    # budget, and ANDing the second in made the field say "converged" for a run
    # that failed the bar on round 1 with nothing flagged to re-research -- the
    # precise case the paragraph above says is not convergence. Intermediate
    # rounds overwrite this on their own Critic pass, so the value the Writer
    # publishes is always the last round's verdict on the bar.
    state.converged = not wants_more

    critic_output = CriticAgentOutput(
        flagged_claims=flagged,
        approved_claims=approved,
        overall_quality_score=computed_overall,
        coverage_score=coverage,
        source_diversity_score=computed_diversity,
        contradiction_rate=computed_contradiction,
        needs_more_research=needs_more,
        model_reported_overall_quality_score=result.overall_quality_score,
        model_reported_source_diversity_score=result.source_diversity_score,
        model_reported_contradiction_rate=result.contradiction_rate,
        model_reported_needs_more_research=result.needs_more_research,
        critic_notes=result.critic_notes,
        tokens_used=inp + out,
        duration_seconds=duration,
    )

    state.critic_output = critic_output
    state.tokens_used_total += inp + out
    state.cost_usd_total += cost
    state.tokens_by_agent["critic"] = state.tokens_by_agent.get("critic", 0) + inp + out

    status_msg = (
        f"Quality score: {computed_overall:.2f} | "
        f"Coverage: {coverage:.2f} | "
        f"{len(flagged)} claims flagged"
    )
    if needs_more:
        status_msg += f" → Triggering re-research round {state.current_round + 2}"

    state.activity_log.append(
        AgentActivityEntry(
            agent_name="Critic Agent",
            status=AgentStatus.COMPLETED,
            message=status_msg,
            tokens_used=inp + out,
            cost_usd=cost,
        )
    )

    log.info(
        "critic_agent_complete",
        job_id=state.job_id,
        quality=computed_overall,
        coverage=coverage,
        flagged=len(flagged),
        needs_more_research=needs_more,
        tokens=inp + out,
    )

    return state


def should_continue_research(state: ResearchState) -> str:
    """
    LangGraph conditional edge: route to re-research or proceed to fact-checking.
    Returns "re_research" or "fact_check"
    """
    if (
        state.critic_output
        and state.critic_output.needs_more_research
        and state.current_round < state.max_rounds - 1
    ):
        return "re_research"
    return "fact_check"
