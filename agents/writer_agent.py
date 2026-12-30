"""
Writer Agent — synthesizes all validated findings into a structured report.

Produces domain-specific output based on report_mode:
- GeneralReport
- CompetitiveIntelligenceReport
- InvestmentThesisReport
- AcademicLitReviewReport

Every report includes a QualityReport with machine-readable quality metrics
and a Contradiction Map section listing every detected conflict.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from urllib.parse import urlparse

import structlog
from pydantic import ValidationError

from agents.llm_client import REASON_MODEL, call_llm, extract_json
from agents.schemas import (
    AcademicLitReviewReport,
    AgentActivityEntry,
    AgentStatus,
    Citation,
    Claim,
    ClaimVerdict,
    CompetitiveIntelligenceReport,
    ConfidenceDistribution,
    ConfidenceLevel,
    ContradictionEntry,
    GeneralReport,
    InvestmentThesisReport,
    QualityReport,
    ReportMode,
    ResearchState,
)

log = structlog.get_logger(__name__)

# Max chars of claim context passed to the Writer LLM
MAX_WRITER_CONTEXT = 30_000

# Output cap for the report call.
#
# 4096 was not enough. A general report carries an executive summary, 4-6 key
# findings, 3-5 detailed sections and a confidence assessment; a real run hit the
# cap mid-sentence, and since the response is JSON, truncation means the whole
# object fails to parse and the entire report is lost. The failure reads as
# "malformed JSON" while actually being "not enough room", which is what made it
# worth spelling out here. Sonnet 4.5 allows far more than this; the token budget
# still bounds the run overall.
WRITER_MAX_TOKENS = 16_000

# Room for the retry. A truncated document cannot be reproduced in the space that
# truncated it, so the second attempt gets more, not the same.
WRITER_RETRY_MAX_TOKENS = 24_000

# Which schema each mode's report should satisfy. schemas.py promises "no raw
# dicts passed between agents"; the Writer was the one boundary still handing
# back unvalidated model output, so the report was the least checked object in
# the pipeline despite being the only one anybody reads.
REPORT_SCHEMA_BY_MODE = {
    ReportMode.GENERAL: GeneralReport,
    ReportMode.COMPETITIVE_INTELLIGENCE: CompetitiveIntelligenceReport,
    ReportMode.INVESTMENT_THESIS: InvestmentThesisReport,
    ReportMode.ACADEMIC_LITERATURE_REVIEW: AcademicLitReviewReport,
}


# How many citations the report lists. Referenced sources are never dropped to
# meet it; see _citations_for_the_report.
CITATION_LIST_CAP = 30


def _match_key(url: str) -> str:
    """
    How a claim's URL is matched against a retrieved source.

    `Claim.source_urls` is model output -- `analyst_agent.py` takes whatever the
    Analyst emitted -- so it reaches us with the cosmetic variation any model
    produces: a trailing slash, a mixed-case host, a `#section` fragment. Those
    name the same page, and matching them byte-for-byte meant a claim whose URL
    differed by one character was treated as citing a source nobody retrieved.
    """
    try:
        parts = urlparse(url.strip())
    except ValueError:
        return url.strip().casefold()
    path = parts.path.rstrip("/") or "/"
    return f"{parts.scheme.casefold()}://{parts.netloc.casefold()}{path}{('?' + parts.query) if parts.query else ''}"


def _build_citations(state: ResearchState) -> list[Citation]:
    """Collect all unique URLs across every research round and number them."""
    seen: dict[str, Citation] = {}
    idx = 1
    today = datetime.now(UTC).strftime("%Y-%m-%d")

    # state.all_sources spans every round; state.search_outputs is only the last
    # one. Reading the accumulator is what keeps round-1 claims cited after the
    # critic loop fires.
    for result in state.all_sources.values():
        if result.url not in seen:
            seen[result.url] = Citation(
                index=idx,
                url=result.url,
                title=result.title[:120],
                domain=result.source_domain or urlparse(result.url).netloc,
                accessed_date=today,
            )
            idx += 1

    # Also add fact-check sources
    for fc_result in state.fact_check_results:
        for url in fc_result.source_urls:
            if url not in seen:
                domain = urlparse(url).netloc
                seen[url] = Citation(
                    index=idx,
                    url=url,
                    title=domain,
                    domain=domain,
                    accessed_date=today,
                )
                idx += 1

    return list(seen.values())


def _build_quality_report(
    state: ResearchState, citations: list[Citation]
) -> QualityReport:
    """Build machine-readable quality metrics for the report."""
    all_claims: list[Claim] = state.collected_claims()

    dist = ConfidenceDistribution(
        high=sum(1 for c in all_claims if c.confidence == ConfidenceLevel.HIGH),
        medium=sum(1 for c in all_claims if c.confidence == ConfidenceLevel.MEDIUM),
        low=sum(1 for c in all_claims if c.confidence == ConfidenceLevel.LOW),
        contested=sum(
            1 for c in all_claims if c.confidence == ConfidenceLevel.CONTESTED
        ),
        inconclusive=sum(
            1 for c in all_claims if c.confidence == ConfidenceLevel.INCONCLUSIVE
        ),
    )

    critic = state.critic_output
    if critic is None:
        # Refuse rather than invent. Every one of the four scores below used to
        # fall back to a literal -- 0.5, 0.5, 0.0, 0.5 -- which the report then
        # published in the same fields, with the same schema_version, as scores
        # the Critic had actually produced. A reader cannot tell the two apart,
        # and `contradiction_rate: 0.0` in particular reads as "no contradictions
        # were found" when it means "nothing looked".
        #
        # The branch is unreachable today: the graph runs critic_review between
        # parallel_analysis and the writer on every path. That is exactly why it
        # was safe to leave wrong, and why it is worth making loud -- if someone
        # later adds a path that skips the Critic, a quiet 0.5 would ship a
        # fabricated quality score to whoever reads the report, while this stops
        # the job with a message naming the cause.
        raise RuntimeError(
            "The Writer was reached with no Critic output, so there are no "
            "quality scores to publish. The graph is expected to run "
            "critic_review before the writer on every path; check build_graph()."
        )

    verified_count = sum(
        1 for r in state.fact_check_results if r.verdict == ClaimVerdict.VERIFIED
    )

    converged = state.converged
    rounds = state.current_round + 1
    convergence_note = (
        f"Report converged after {rounds} research round(s)."
        if converged
        else (
            f"Did not converge: {rounds} of {state.max_rounds} round(s) used and "
            "the Critic's quality bar was not met."
        )
    )
    if state.fact_check_results:
        inconclusive = sum(
            1
            for r in state.fact_check_results
            if r.verdict == ClaimVerdict.INCONCLUSIVE
        )
        if inconclusive:
            convergence_note += f" {inconclusive} claim(s) remain inconclusive."

    return QualityReport(
        coverage_score=critic.coverage_score,
        source_diversity_score=critic.source_diversity_score,
        contradiction_rate=critic.contradiction_rate,
        overall_quality_score=critic.overall_quality_score,
        confidence_distribution=dist,
        re_research_rounds=rounds,
        total_sources_consulted=len(citations),
        total_claims_extracted=len(all_claims),
        claims_flagged_by_critic=len(critic.flagged_claims),
        claims_verified_by_fact_checker=verified_count,
        converged=converged,
        convergence_note=convergence_note,
    )


def _build_contradiction_map(state: ResearchState) -> list[ContradictionEntry]:
    """Extract detected contradictions and fact-check results into a structured map."""
    entries: list[ContradictionEntry] = []

    # From Analyst-detected contradictions
    for claim in state.collected_claims():
        if claim.contradiction_detail and claim.contradicting_sources > 0:
            sources = claim.source_urls
            source_a = sources[0] if sources else "Source A"
            source_b = sources[1] if len(sources) > 1 else "Source B"
            entries.append(
                ContradictionEntry(
                    topic=claim.text[:80],
                    source_a=source_a,
                    source_a_claim=claim.text,
                    source_b=source_b,
                    source_b_claim=claim.contradiction_detail,
                    resolution="Claim retained with CONTESTED confidence — conflicting evidence noted.",
                )
            )

    # From Fact-Checker contradictions
    for fc in state.fact_check_results:
        if fc.verdict == ClaimVerdict.CONTRADICTED:
            entries.append(
                ContradictionEntry(
                    topic=fc.claim_text[:80],
                    source_a="Original source",
                    source_a_claim=fc.claim_text,
                    source_b=fc.source_urls[0]
                    if fc.source_urls
                    else "Verification source",
                    source_b_claim=fc.evidence[:200],
                    resolution="Claim marked as CONTRADICTED by independent fact-check.",
                )
            )

    return entries[:10]  # cap at 10 entries for readability


def _approved_claims(state: ResearchState) -> list:
    """The claims the Writer is given: the Critic's set, or everything."""
    if state.critic_output:
        return list(state.critic_output.approved_claims)
    return list(state.collected_claims())


def _citations_for_the_report(state: ResearchState, all_citations: list) -> list:
    """
    The citations the Writer is shown, which are exactly the ones published.

    Every source an approved claim cites comes first, in the order the claims
    mention them, and is renumbered from 1. Sources that no claim cites fill the
    rest up to CITATION_LIST_CAP.

    The cap used to be a flat `citations[:30]` over an arbitrary order -- the
    order URLs happened to enter `state.all_sources` -- so a source a claim
    relied on was dropped whenever it fell past position 30, while a source
    nothing referenced was kept. The cap exists to bound the prompt, not to
    decide which evidence a reader may check, so it now only ever drops
    unreferenced extras. If the claims themselves cite more than the cap, the
    list grows: a report whose citations do not resolve is the defect, and
    prompt size is the lesser cost.
    """
    by_key = {_match_key(c.url): c for c in all_citations}
    ordered: list = []
    seen: set[str] = set()

    for claim in _approved_claims(state):
        for url in claim.source_urls:
            key = _match_key(url)
            if key in by_key and key not in seen:
                seen.add(key)
                ordered.append(by_key[key])

    for citation in all_citations:
        if len(ordered) >= CITATION_LIST_CAP:
            break
        key = _match_key(citation.url)
        if key not in seen:
            seen.add(key)
            ordered.append(citation)

    return [c.model_copy(update={"index": i}) for i, c in enumerate(ordered, 1)]


def _build_claims_context(state: ResearchState, index_by_url: dict[str, int]) -> str:
    """
    A compact summary of the approved claims for the Writer LLM.

    Claims are labelled `Claim N:` and their sources are given as citation
    NUMBERS, both deliberately. This block used to number claims `[1]`, `[2]`
    while the citation list numbered URLs `[1]`, `[2]` independently, so the
    model received two meanings for the same token in one prompt -- and was then
    told to "cite sources using their URLs", which it did, copying URLs out of
    the `Sources:` lines here. Those lines were raw URLs with no relation to the
    citation list, so in the recorded run 13 of 17 inline-cited URLs appear
    nowhere in the report's own citations. Now `[N]` means a citation and nothing
    else.

    Every URL a claim carries that names a retrieved source is in the list the
    reader gets, matched by `_match_key` so cosmetic variation does not lose it.
    A URL that matches nothing retrieved is printed on its own labelled line
    rather than numbered -- it is not a citation, because nothing fetched it,
    and dropping it silently made a claim resting on an invented URL look
    unsourced instead of flagging it.
    """
    lines = []
    claims = _approved_claims(state)

    for i, claim in enumerate(claims, 1):
        conf = claim.confidence.value.upper()
        lines.append(f"Claim {i} [{conf}]: {claim.text}")
        if claim.data_point:
            lines.append(f"    Data: {claim.data_point}")
        refs = []
        unmatched = []
        for url in claim.source_urls:
            number = index_by_url.get(_match_key(url))
            if number is None:
                unmatched.append(url)
            else:
                refs.append(f"[{number}]")
        if refs:
            lines.append(f"    Sources: {', '.join(refs)}")
        if unmatched:
            # Shown, not dropped. A URL the Analyst produced that matches no
            # retrieved source is either a page the search never returned or one
            # the model invented, and either way the Writer needs to see that the
            # claim rests on it. Silently removing it left the claim looking
            # unsourced, which is how a model-invented URL disappears from view
            # instead of being caught. It is labelled rather than numbered
            # because it is not a citation: nothing fetched it.
            lines.append(
                "    Cited by the model but matching no retrieved source "
                f"(do not cite): {', '.join(unmatched[:2])}"
            )

    # Also include verified fact-checks
    for fc in state.fact_check_results:
        if fc.verdict == ClaimVerdict.VERIFIED:
            lines.append(f"[FC-VERIFIED] {fc.claim_text}")

    return "\n".join(lines)[:MAX_WRITER_CONTEXT]


async def run_writer_agent(state: ResearchState) -> ResearchState:
    """
    LangGraph node: Synthesize all validated findings into the final report.
    """
    log.info("writer_agent_start", job_id=state.job_id, mode=state.report_mode.value)

    state.activity_log.append(
        AgentActivityEntry(
            agent_name="Writer Agent",
            status=AgentStatus.RUNNING,
            message=f"Writing {state.report_mode.value} report...",
        )
    )

    all_citations = _build_citations(state)
    # total_sources_consulted counts everything consulted, not everything listed,
    # so the quality report keeps the full set.
    quality = _build_quality_report(state, all_citations)
    contradictions = _build_contradiction_map(state)

    published = _citations_for_the_report(state, all_citations)
    index_by_url = {_match_key(c.url): c.index for c in published}
    claims_context = _build_claims_context(state, index_by_url)

    citation_refs = "\n".join(f"[{c.index}] {c.title} — {c.url}" for c in published)

    mode = state.report_mode
    t0 = time.perf_counter()

    # ---- Mode-specific prompt and structure ----
    if mode == ReportMode.COMPETITIVE_INTELLIGENCE:
        system = """You are a senior competitive intelligence analyst writing a professional report.
Structure your response as valid JSON with these exact fields:
{
  "title": "string",
  "executive_summary": "string (2-3 paragraphs)",
  "market_overview": "string (1-2 paragraphs)",
  "competitors": [
    {"name": "string", "strengths": ["..."], "weaknesses": ["..."], 
     "market_position": "string", "notable_differentiators": ["..."]}
  ],
  "competitive_matrix_summary": "string",
  "whitespace_opportunities": ["string"],
  "strategic_recommendations": ["string"]
}
Use the approved claims and cite sources by URL where possible."""

    elif mode == ReportMode.INVESTMENT_THESIS:
        system = """You are a senior investment analyst writing a thesis report.
Structure your response as valid JSON with these exact fields:
{
  "title": "string",
  "executive_summary": "string",
  "market_sizing": {"TAM": "string", "SAM": "string", "SOM": "string"},
  "thesis_statement": "string",
  "bull_case": ["string"],
  "bear_case": ["string"],
  "risk_factors": ["string"],
  "comparable_transactions": ["string"],
  "key_metrics": {"metric_name": "value"}
}"""

    elif mode == ReportMode.ACADEMIC_LITERATURE_REVIEW:
        system = """You are an academic researcher writing a literature review.
Structure your response as valid JSON with these exact fields:
{
  "title": "string",
  "abstract": "string",
  "introduction": "string",
  "related_works": [{"title": "string", "authors": "string", "year": "string", "summary": "string", "relevance": "string"}],
  "methodology_comparison": "string",
  "key_findings_synthesis": "string",
  "research_gaps": ["string"],
  "future_directions": ["string"]
}"""

    else:  # GENERAL
        system = """You are a research analyst writing a comprehensive report.
Structure your response as valid JSON with these exact fields:
{
  "title": "string",
  "executive_summary": "string (2-3 paragraphs)",
  "key_findings": ["string"],
  "detailed_sections": {"section_name": "section_content"},
  "confidence_assessment": "string",
  "limitations": "string"
}
Include 4-6 key findings and 3-5 detailed sections."""

    user = f"""Research query: {state.query}

Approved research claims ({quality.total_claims_extracted} total, {quality.claims_flagged_by_critic} flagged):
{claims_context}

Available citations:
{citation_refs}

Quality context:
- Coverage score: {quality.coverage_score:.2f}
- Source diversity: {quality.source_diversity_score:.2f}
- Research rounds: {quality.re_research_rounds}
- Convergence: {quality.convergence_note}

Write a comprehensive, well-structured report based on this research.
Cite sources by their citation number in square brackets, e.g. [4] or [2][7].
Use only the numbers listed under "Available citations" above — every source a
claim relies on is there. Do not write URLs inline. Be factual and precise."""

    # The effective cap, computed the same way call_llm clamps it, so the
    # truncation check below compares against what the model was actually given
    # rather than what we asked for. On a nearly-spent budget these differ.
    writer_budget = state.token_budget - state.tokens_used_total
    effective_cap = min(WRITER_MAX_TOKENS, max(256, writer_budget))

    try:
        text, inp, out, cost = await call_llm(
            system=system,
            user=user,
            model=REASON_MODEL,
            max_tokens=WRITER_MAX_TOKENS,
            temperature=0.3,
            agent_name="writer",
            token_budget_remaining=writer_budget,
        )
    except Exception as e:
        log.error("writer_llm_failed", error=str(e))
        state.errors.append(f"Writer failed: {e}")
        # The Writer is the last node: with no report there is nothing to serve,
        # so this has to be fatal. Returning without it marked the job "completed"
        # with report=None, and GET /report/{id} then 404'd on a job the UI had
        # just shown as successful.
        state.fatal_error = f"Writer failed: {e}"
        state.activity_log.append(
            AgentActivityEntry(
                agent_name="Writer Agent",
                status=AgentStatus.FAILED,
                message=f"Writer failed: {str(e)[:200]}",
            )
        )
        return state

    duration = time.perf_counter() - t0

    # Parse writer output into a structured report. extract_json ignores fences
    # and any note the model appends after the closing brace.
    try:
        report_dict = extract_json(text, expect=dict)
    except ValueError as first_error:
        # Two different failures land here and they need opposite responses.
        #
        # Truncation: the model filled its output budget and stopped mid-token,
        # so the JSON is incomplete rather than wrong. Asking it to "fix" the
        # text cannot work — the corrected document is necessarily longer than
        # the one that already did not fit. Re-write it, with more room and an
        # instruction to be more economical.
        #
        # Malformed: the model closed an object with the wrong bracket or
        # similar. Here the content is all present and only the syntax is bad,
        # so a repair pass is both cheaper and more faithful than re-writing.
        truncated = out >= effective_cap
        retry_budget = state.token_budget - state.tokens_used_total - (inp + out)

        if truncated:
            log.warning(
                "writer_output_truncated_rewriting",
                job_id=state.job_id,
                output_tokens=out,
                cap=effective_cap,
            )
            retry_system = (
                system
                + "\n\nIMPORTANT: keep the whole response under "
                + f"{WRITER_RETRY_MAX_TOKENS // 2} tokens. Prefer fewer, tighter "
                "sections over long prose. The response MUST be complete, valid "
                "JSON ending with a closing brace — a truncated report is unusable."
            )
            retry_user = user
            retry_label = "writer_retry"
        else:
            log.warning("writer_json_invalid_attempting_repair", error=str(first_error))
            retry_system = (
                "You fix malformed JSON. Return ONLY the corrected JSON object. "
                "Preserve all content exactly; change only the syntax. "
                "Do not add commentary, explanation, or markdown fences."
            )
            retry_user = f"This JSON does not parse ({first_error}). Return it corrected:\n\n{text}"
            retry_label = "writer_repair"

        try:
            retried, r_inp, r_out, r_cost = await call_llm(
                system=retry_system,
                user=retry_user,
                model=REASON_MODEL,
                max_tokens=WRITER_RETRY_MAX_TOKENS,
                agent_name=retry_label,
                token_budget_remaining=retry_budget,
            )
            inp += r_inp
            out += r_out
            cost += r_cost
            report_dict = extract_json(retried, expect=dict)
            log.info("writer_recovered", job_id=state.job_id, via=retry_label)
        except Exception as retry_error:
            log.warning(
                "writer_recovery_failed", via=retry_label, error=str(retry_error)
            )
            report_dict = None

    if not isinstance(report_dict, dict):
        # Last resort: the research is done and paid for, so surface it as prose
        # rather than throwing away a completed pipeline over a formatting slip.
        # Strip the code fence so the reader gets text, not a wall of raw JSON.
        log.error("writer_json_unrecoverable", job_id=state.job_id)
        state.errors.append("Writer returned malformed JSON; raw output preserved.")
        body = text.strip()
        if body.startswith("```"):
            body = body.split("\n", 1)[-1]
        body = body.removesuffix("```").strip()
        notice = (
            "The report could not be parsed into sections. The model's full "
            "output is reproduced below."
        )
        failed = "Report parsing failed — raw model output included above."

        # Written into the fields the REQUESTED mode actually renders.
        #
        # This used to build a general-shaped dict whatever the mode was, so
        # `render_report_markdown` -- which reads `detailed_sections` only in
        # its general branch -- dropped the entire salvaged output for the other
        # three modes and emitted a title over empty headings. The academic mode
        # dropped the notice too, because that branch reads `abstract` rather
        # than `executive_summary`, so the reader was not even told the parse had
        # failed. The whole point of this path is that the research is already
        # paid for; silently discarding it in three modes out of four defeats it.
        fallback_by_mode = {
            "competitive_intelligence": {
                "executive_summary": notice,
                "market_overview": body,
                "competitive_matrix_summary": failed,
            },
            "investment_thesis": {
                "executive_summary": notice,
                "thesis_statement": body,
                "risk_factors": [failed],
            },
            "academic_literature_review": {
                "abstract": notice,
                "introduction": body,
                "research_gaps": [failed],
            },
        }
        report_dict = {
            "title": f"Research Report: {state.query[:80]}",
            "confidence_assessment": quality.convergence_note,
            "limitations": failed,
            **fallback_by_mode.get(
                mode,
                {
                    "executive_summary": notice,
                    "key_findings": [],
                    "detailed_sections": {"Full Report": body},
                },
            ),
        }

    # Inject shared fields into all report modes
    report_dict["citations"] = [c.model_dump() for c in published]
    report_dict["quality"] = quality.model_dump()
    report_dict["contradictions"] = [c.model_dump() for c in contradictions]
    report_dict.setdefault("title", f"Research Report: {state.query[:80]}")
    report_dict["schema_version"] = "1.0"

    # Validate against the mode's schema so a missing section is a logged,
    # visible defect rather than a key the frontend silently renders as blank.
    # Non-fatal on purpose: a report that is 90% there still beats no report,
    # and the reader is told what was missing.
    schema = REPORT_SCHEMA_BY_MODE.get(mode)
    if schema is not None:
        try:
            schema.model_validate(report_dict)
        except ValidationError as ve:
            missing = sorted({str(err["loc"][0]) for err in ve.errors() if err["loc"]})
            log.warning(
                "writer_report_schema_mismatch",
                job_id=state.job_id,
                mode=mode.value,
                fields=missing,
            )
            state.errors.append(
                f"Report did not match the {mode.value} schema: {', '.join(missing)}"
            )
            # Worded for both causes. On the ordinary path the model did omit
            # these; on the salvage path above, the fallback did -- it fills
            # only the fields its mode renders, so saying "the model omitted
            # them" there blamed the model for this file's own choice.
            report_dict["limitations"] = (
                str(report_dict.get("limitations", "")).rstrip()
                + f"\n\nSections not present in this report: {', '.join(missing)}."
            ).strip()

    state.final_report = report_dict
    state.tokens_used_total += inp + out
    state.cost_usd_total += cost
    state.tokens_by_agent["writer"] = state.tokens_by_agent.get("writer", 0) + inp + out

    state.activity_log.append(
        AgentActivityEntry(
            agent_name="Writer Agent",
            status=AgentStatus.COMPLETED,
            message=f"Report written: '{report_dict.get('title', 'Untitled')}' | {len(published)} citations | {len(contradictions)} contradictions mapped",
            tokens_used=inp + out,
            cost_usd=cost,
        )
    )

    log.info(
        "writer_agent_complete",
        job_id=state.job_id,
        mode=mode.value,
        citations=len(published),
        contradictions=len(contradictions),
        tokens=inp + out,
        cost=cost,
        duration=round(duration, 3),
    )

    return state
