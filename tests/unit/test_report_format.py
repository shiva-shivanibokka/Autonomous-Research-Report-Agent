"""Unit tests for report -> Markdown rendering."""

import pytest

from agents.report_format import render_report_markdown


def test_empty_report():
    assert "not available" in render_report_markdown({}, "general").lower()


def test_general_report_sections_and_citations():
    report = {
        "title": "State of AI Agents 2026",
        "executive_summary": "Agents are everywhere.",
        "key_findings": ["Finding one", "Finding two"],
        "detailed_sections": {"Adoption": "Rising fast."},
        "confidence_assessment": "High overall.",
        "limitations": "Web-sourced only.",
        "citations": [
            {
                "index": 1,
                "title": "Example",
                "url": "https://example.com",
                "domain": "example.com",
                "accessed_date": "2026-07-12",
            }
        ],
    }
    md = render_report_markdown(report, "general")
    assert "# State of AI Agents 2026" in md
    assert "## Key Findings" in md
    assert "- Finding one" in md
    assert "## Adoption" in md  # dynamic detailed section
    assert "https://example.com" in md
    assert "Citations (1 sources)" in md


def test_competitive_report_lists_competitors():
    report = {
        "title": "CI Report",
        "executive_summary": "s",
        "market_overview": "o",
        "competitors": [
            {
                "name": "Acme",
                "market_position": "leader",
                "strengths": ["fast"],
                "weaknesses": ["pricey"],
            }
        ],
        "competitive_matrix_summary": "m",
        "whitespace_opportunities": ["gap"],
        "strategic_recommendations": ["do x"],
    }
    md = render_report_markdown(report, "competitive_intelligence")
    assert "### Acme" in md
    assert "Whitespace Opportunities" in md


def test_contradiction_map_rendered_when_present():
    report = {
        "title": "T",
        "executive_summary": "s",
        "key_findings": [],
        "detailed_sections": {},
        "confidence_assessment": "",
        "limitations": "",
        "citations": [],
        "contradictions": [
            {
                "topic": "Market size",
                "source_a_claim": "$10B",
                "source_b_claim": "$20B",
                "resolution": "range",
            }
        ],
    }
    md = render_report_markdown(report, "general")
    assert "Contradiction Map" in md
    assert "Market size" in md


def test_citations_render_as_separate_list_items():
    """
    Markdown folds consecutive non-blank lines into one paragraph. The citation
    block used to emit one plain line per source, so all 30 collapsed into a
    single run-on block that was unreadable as a source list.
    """
    report = {
        "title": "T",
        "citations": [
            {
                "index": 1,
                "url": "https://a.example/x",
                "title": "First source",
                "domain": "a.example",
                "accessed_date": "2026-08-24",
            },
            {
                "index": 2,
                "url": "https://b.example/y",
                "title": "Second source",
                "domain": "b.example",
                "accessed_date": "2026-08-24",
            },
        ],
    }
    md = render_report_markdown(report, "general")

    # A blank line after the heading, and every citation is its own list item.
    assert "## Citations (2 sources)\n" in md
    assert (
        "1. [First source](https://a.example/x) — a.example (accessed 2026-08-24)" in md
    )
    assert (
        "2. [Second source](https://b.example/y) — b.example (accessed 2026-08-24)"
        in md
    )

    # No two citations share a line.
    cite_lines = [ln for ln in md.splitlines() if ln.strip().startswith(("1.", "2."))]
    assert len(cite_lines) == 2


def test_citation_without_domain_or_date_still_renders():
    report = {
        "title": "T",
        "citations": [{"index": 1, "url": "https://a.example", "title": "Bare"}],
    }
    md = render_report_markdown(report, "general")
    assert "1. [Bare](https://a.example)" in md
    assert "—" not in md.split("## Citations")[1]


# ---------------------------------------------------------------------------
# The salvage path, and a renderer that has to survive the model
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mode",
    [
        "general",
        "competitive_intelligence",
        "investment_thesis",
        "academic_literature_review",
    ],
)
def test_unparseable_writer_output_survives_in_every_report_mode(monkeypatch, mode):
    """
    When the Writer's JSON neither parses nor repairs, the research is already
    done and paid for, so the raw output is salvaged into a report. That
    fallback used to be built in the general shape whatever the mode was, and
    `render_report_markdown` reads `detailed_sections` only in its general
    branch -- so three modes out of four rendered a title over empty headings
    and dropped the salvaged text entirely. The academic branch dropped the
    "parsing failed" notice too, because it reads `abstract`, so the reader was
    not even told why the report was blank.
    """
    import asyncio

    from agents.report_format import render_report_markdown
    from agents.schemas import (
        AnalystAgentOutput,
        Claim,
        ConfidenceLevel,
        CriticAgentOutput,
        ReportMode,
        ResearchState,
    )

    body = "THE-PAID-FOR-MODEL-OUTPUT"

    async def unparseable(*, system, user, agent_name="unknown", **_):
        return body, 10, 10, 0.0

    # Patched where it is USED, not where it is defined. writer_agent.py does
    # `from agents.llm_client import call_llm`, so it holds its own reference
    # and patching the client module leaves it untouched -- which made this
    # test pass alone (it imported the writer after the patch, so the import
    # picked up the stub) and fail in the full suite, where another module had
    # already imported the writer. An order-dependent test is worse than none.
    import agents.writer_agent as writer_module

    monkeypatch.setattr(writer_module, "call_llm", unparseable)

    from agents.writer_agent import run_writer_agent

    state = ResearchState(
        query="Does this question look long enough?", report_mode=ReportMode(mode)
    )
    state.analyst_outputs = [
        AnalystAgentOutput(
            sub_question="sq",
            key_claims=[
                Claim(
                    text="c",
                    source_urls=["https://a.example/1"],
                    confidence=ConfidenceLevel.MEDIUM,
                    supporting_sources=1,
                )
            ],
            contradictions_found=0,
            avg_confidence=0.5,
        )
    ]
    # The graph runs critic_review before the writer on its one incoming edge,
    # so a state that reaches the writer always carries critic output. This
    # fixture used to leave it unset -- harmless while the Writer invented
    # 0.5/0.5/0.0/0.5 in its place, and the reason that invention went unnoticed.
    # The Writer now refuses rather than publish a fabricated quality score, so
    # the fixture says what the pipeline guarantees.
    claim = state.analyst_outputs[0].key_claims[0]
    state.critic_output = CriticAgentOutput(
        flagged_claims=[],
        approved_claims=[claim],
        overall_quality_score=0.7,
        coverage_score=0.7,
        source_diversity_score=0.6,
        contradiction_rate=0.0,
        needs_more_research=False,
        critic_notes="fixture",
    )

    asyncio.run(run_writer_agent(state))

    markdown = render_report_markdown(state.final_report or {}, mode=mode)
    assert body in markdown, f"{mode} threw away the output it had already paid for"
    assert "parsing failed" in markdown.lower(), f"{mode} does not say why it is bare"


@pytest.mark.parametrize(
    ("field", "value", "owning_mode", "must_appear"),
    [
        ("detailed_sections", ["Section A", "Section B"], "general", "Section A"),
        ("detailed_sections", "a bare string", "general", "a bare string"),
        ("key_findings", "a bare string", "general", "a bare string"),
        ("competitors", ["NameOnly"], "competitive_intelligence", "NameOnly"),
        (
            "market_sizing",
            ["not", "a", "mapping"],
            "investment_thesis",
            "mapping",
        ),
        ("related_works", ["NameOnly"], "academic_literature_review", "NameOnly"),
        (
            "research_gaps",
            {"gap": "described as a mapping"},
            "academic_literature_review",
            "described as a mapping",
        ),
        ("competitors", {"name": "LoneDict"}, "competitive_intelligence", "LoneDict"),
        ("citations", "not a list", "general", None),
        ("contradictions", "not a list", "general", None),
    ],
)
def test_a_wrong_typed_field_degrades_instead_of_breaking_every_later_read(
    field, value, owning_mode, must_appear
):
    """
    `writer_agent` validates the report against its mode schema NON-FATALLY --
    a wrong-typed section is logged and stored anyway, on purpose, because 90%
    of a report beats none. `api/main.py` then renders the stored dict on every
    `GET /report/{job_id}`, so a field the renderer could not iterate turned
    every later read of that report into a 500, for ever, on a job recorded as
    completed. One malformed model reply, and the report was unreachable.

    Two things are asserted, because the first version of this test asserted
    only that nothing raised -- which would have passed with every helper
    returning empty. The content has to SURVIVE, in the mode that renders that
    field; `citations` and `contradictions` are built by the Writer from typed
    models, so for those "did not raise" is the whole contract.
    """
    from agents.report_format import render_report_markdown

    for mode in (
        "general",
        "competitive_intelligence",
        "investment_thesis",
        "academic_literature_review",
    ):
        markdown = render_report_markdown({"title": "T", field: value}, mode=mode)
        assert markdown.startswith("# T")
        if mode == owning_mode and must_appear is not None:
            assert must_appear in markdown, (
                f"{mode} renders {field}, so its content must not vanish"
            )
