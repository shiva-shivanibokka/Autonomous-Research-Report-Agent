"""
Render a structured report dict (any of the four report modes) into Markdown.

Single source of truth for report formatting — used by the API so the frontend
can render one Markdown string instead of re-implementing four mode-specific
layouts in TypeScript.
"""

from __future__ import annotations


def _as_mapping(value: object) -> dict:
    """
    A model-supplied field read as `{heading: prose}`.

    Every field here arrives from an LLM, so the dict was always read with
    `.get()` -- and then `.items()` was called on whatever came back. A Writer
    that returned `detailed_sections` as a list or a string raised
    AttributeError inside the renderer, and because `api/main.py` renders the
    stored dict on every read, that made each later fetch of the report a 500,
    permanently, on a job recorded as completed. The schema check in
    writer_agent is deliberately non-fatal, so a wrong-typed section is stored
    by design; the renderer has to survive it.

    A non-mapping is not discarded -- it is presented under one heading, so the
    reader still gets the content.
    """
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        return {"Report": value}
    if isinstance(value, (list, tuple)) and value:
        return {f"Section {i}": str(v) for i, v in enumerate(value, 1)}
    return {}


def _as_records(value: object) -> list[dict]:
    """
    A model-supplied list of objects (competitors, related works).

    A lone dict becomes a one-item list rather than being dropped: discarding it
    would contradict `_as_mapping` above, which presents a wrong-shaped value
    instead of losing it, and a model that returns one object where a list was
    asked for is the commonest shape error of the two.
    """
    if isinstance(value, dict):
        return [value]
    if not isinstance(value, (list, tuple)):
        return []
    return [
        v if isinstance(v, dict) else {"name": str(v), "title": str(v)} for v in value
    ]


def _as_bullets(value: object) -> list[str]:
    """A model-supplied list of strings. A bare string is one bullet, not N chars."""
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        return [f"**{k}:** {v}" for k, v in value.items()]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return []


def render_report_markdown(report: dict, mode: str) -> str:
    """Turn a report dict + its mode into a Markdown document."""
    if not report:
        return "_Report not available._"

    lines: list[str] = [f"# {report.get('title', 'Research Report')}\n"]

    if mode == "competitive_intelligence":
        lines.append(f"## Executive Summary\n{report.get('executive_summary', '')}\n")
        lines.append(f"## Market Overview\n{report.get('market_overview', '')}\n")
        for comp in _as_records(report.get("competitors")):
            lines.append(f"### {comp.get('name', 'Competitor')}")
            lines.append(f"**Position:** {comp.get('market_position', '')}")
            lines.append(f"**Strengths:** {', '.join(comp.get('strengths', []))}")
            lines.append(f"**Weaknesses:** {', '.join(comp.get('weaknesses', []))}\n")
        lines.append(
            f"## Competitive Matrix\n{report.get('competitive_matrix_summary', '')}\n"
        )
        lines.append(
            "## Whitespace Opportunities\n"
            + "\n".join(
                f"- {w}" for w in _as_bullets(report.get("whitespace_opportunities"))
            )
        )
        lines.append(
            "\n## Strategic Recommendations\n"
            + "\n".join(
                f"- {r}" for r in _as_bullets(report.get("strategic_recommendations"))
            )
        )

    elif mode == "investment_thesis":
        lines.append(f"## Executive Summary\n{report.get('executive_summary', '')}\n")
        lines.append(f"## Thesis\n{report.get('thesis_statement', '')}\n")
        sizing = _as_mapping(report.get("market_sizing"))
        if sizing:
            lines.append(
                "## Market Sizing\n"
                + "\n".join(f"- **{k}:** {v}" for k, v in sizing.items())
            )
        lines.append(
            "\n## Bull Case\n"
            + "\n".join(f"- {b}" for b in _as_bullets(report.get("bull_case")))
        )
        lines.append(
            "\n## Bear Case\n"
            + "\n".join(f"- {b}" for b in _as_bullets(report.get("bear_case")))
        )
        lines.append(
            "\n## Risk Factors\n"
            + "\n".join(f"- {r}" for r in _as_bullets(report.get("risk_factors")))
        )

    elif mode == "academic_literature_review":
        lines.append(f"## Abstract\n{report.get('abstract', '')}\n")
        lines.append(f"## Introduction\n{report.get('introduction', '')}\n")
        for work in _as_records(report.get("related_works")):
            title = work.get("title", "Untitled")
            authors = work.get("authors", "")
            year = work.get("year", "")
            summary = work.get("summary", "")
            lines.append(f"### {title} ({authors}, {year})\n{summary}\n")
        lines.append(
            f"## Methodology Comparison\n{report.get('methodology_comparison', '')}\n"
        )
        lines.append(
            f"## Key Findings Synthesis\n{report.get('key_findings_synthesis', '')}\n"
        )
        lines.append(
            "\n## Research Gaps\n"
            + "\n".join(f"- {g}" for g in _as_bullets(report.get("research_gaps")))
        )
        lines.append(
            "\n## Future Directions\n"
            + "\n".join(f"- {d}" for d in _as_bullets(report.get("future_directions")))
        )

    else:  # general
        lines.append(f"## Executive Summary\n{report.get('executive_summary', '')}\n")
        lines.append(
            "## Key Findings\n"
            + "\n".join(f"- {f}" for f in _as_bullets(report.get("key_findings")))
        )
        for section, content in _as_mapping(report.get("detailed_sections")).items():
            lines.append(f"\n## {section}\n{content}")
        lines.append(
            f"\n## Confidence Assessment\n{report.get('confidence_assessment', '')}"
        )
        lines.append(f"\n## Limitations\n{report.get('limitations', '')}")

    # Contradiction map — shared across modes
    # Guarded like the rest. The Writer builds these from typed models, so a
    # bad shape is unreachable today -- but "unreachable" is a property of the
    # current caller, not of this function, and this is the only renderer the
    # API has.
    contradictions = _as_records(report.get("contradictions"))
    if contradictions:
        lines.append("\n## Contradiction Map")
        for c in contradictions:
            lines.append(f"\n**{c.get('topic', '')}**")
            lines.append(f"- Source A: {c.get('source_a_claim', '')}")
            lines.append(f"- Source B: {c.get('source_b_claim', '')}")
            lines.append(f"- Resolution: *{c.get('resolution', '')}*")

    # Citations — shared across modes.
    #
    # Emitted as a Markdown list. They used to be one plain line each, and
    # Markdown folds consecutive non-blank lines into a single paragraph — so all
    # 30 citations rendered as one unreadable run-on block. A list marker makes
    # each its own item, which is what the source lines already implied.
    #
    # Every citation in the report is rendered. This loop used to cut to
    # `citations[:30]` while the heading above it counted `len(citations)`, so a
    # report carrying more than 30 announced the true number and then listed
    # thirty -- the heading was the only place the missing ones were mentioned.
    # The published set is chosen once, in writer_agent._citations_for_the_report,
    # which keeps every source a claim relies on and caps only the extras. A
    # second cap here could only drop evidence that function deliberately kept.
    citations = _as_records(report.get("citations"))
    if citations:
        lines.append(f"\n## Citations ({len(citations)} sources)\n")
        for c in citations:
            title = c.get("title") or c.get("url", "")
            domain = c.get("domain", "")
            accessed = c.get("accessed_date", "")
            suffix = f" — {domain}" if domain else ""
            suffix += f" (accessed {accessed})" if accessed else ""
            lines.append(f"{c.get('index', '')}. [{title}]({c.get('url', '')}){suffix}")

    return "\n".join(lines)
