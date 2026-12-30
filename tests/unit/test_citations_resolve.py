"""
The report's inline citations used to point at nothing.

Two numbering schemes went into one prompt. `_build_claims_context` numbered
claims `[1]`, `[2]`, ... and listed each claim's raw URLs; the citation list
numbered URLs `[1]`, `[2]`, ... independently and was cut to the first 30 by the
order they happened to enter `state.all_sources`. The Writer was then told to
"cite sources using their URLs", so it copied URLs out of the claims -- which
had no relation to the list. In the recorded run, 13 of 17 inline-cited URLs
appear nowhere in the report's own citations, and a reader could not check them.

Two things fix it, and both are tested here: `[N]` now means a citation and only
a citation, and a source an approved claim relies on is never dropped to meet the
list cap. The cap now only ever drops sources nothing referenced.
"""

from __future__ import annotations

import pytest

from agents.schemas import (
    AnalystAgentOutput,
    Claim,
    ReportMode,
    ResearchState,
    SearchResult,
)
from agents.writer_agent import (
    CITATION_LIST_CAP,
    _build_citations,
    _build_claims_context,
    _citations_for_the_report,
    _match_key,
)


def _state(n_sources: int, claim_urls: list[list[str]]) -> ResearchState:
    state = ResearchState(
        job_id="job",
        query="a query long enough to pass",
        report_mode=ReportMode.GENERAL,
    )
    for i in range(1, n_sources + 1):
        url = f"https://site{i}.example/p"
        state.all_sources[url] = SearchResult(
            url=url,
            title=f"T{i}",
            content="c",
            snippet="s",
            relevance_score=0.5,
            source_domain=f"site{i}.example",
        )
    claims = [
        Claim(
            text=f"claim {n}",
            source_urls=urls,
            confidence="high",
            supporting_sources=len(urls),
            contradicting_sources=0,
        )
        for n, urls in enumerate(claim_urls, 1)
    ]
    state.analyst_outputs = [
        AnalystAgentOutput(
            key_claims=claims,
            summary="s",
            sub_question="sq",
            contradictions_found=0,
            avg_confidence=0.8,
        )
    ]
    return state


def _published(state: ResearchState):
    return _citations_for_the_report(state, _build_citations(state))


def _index(state: ResearchState) -> dict[str, int]:
    """The map run_writer_agent builds: keyed the way claims are matched."""
    return {_match_key(c.url): c.index for c in _published(state)}


def test_a_source_a_claim_relies_on_is_never_dropped_to_meet_the_cap():
    """
    The defect in one test. Sources 35 and 40 sit past position 30, so the old
    `citations[:30]` cut them while keeping 30 sources no claim had used.
    """
    late = ["https://site35.example/p", "https://site40.example/p"]
    state = _state(40, [late, ["https://site2.example/p"]])

    index_by_url = _index(state)

    for url in [*late, "https://site2.example/p"]:
        assert _match_key(url) in index_by_url, (
            f"{url} is cited by a claim but not listed"
        )


def test_referenced_sources_are_numbered_first():
    state = _state(40, [["https://site35.example/p", "https://site40.example/p"]])
    published = _published(state)
    assert [c.url for c in published[:2]] == [
        "https://site35.example/p",
        "https://site40.example/p",
    ]
    assert [c.index for c in published[:2]] == [1, 2]


def test_the_numbers_run_from_one_without_gaps():
    """Renumbering is the point: a list that starts at [31] cannot be read."""
    state = _state(40, [["https://site35.example/p"]])
    published = _published(state)
    assert [c.index for c in published] == list(range(1, len(published) + 1))


def test_unreferenced_sources_are_what_the_cap_drops():
    state = _state(40, [["https://site35.example/p"]])
    published = _published(state)
    assert len(published) == CITATION_LIST_CAP


def test_the_list_grows_rather_than_drop_evidence_a_claim_used():
    """
    If the claims themselves cite more than the cap, the cap yields. A report
    whose citations do not resolve is the defect; prompt size is the lesser cost.
    """
    many = [f"https://site{i}.example/p" for i in range(1, CITATION_LIST_CAP + 6)]
    state = _state(40, [many])
    published = _published(state)
    assert len(published) == len(many) > CITATION_LIST_CAP
    listed = {c.url for c in published}
    assert set(many) <= listed


def test_every_number_a_claim_cites_exists_in_the_list():
    """
    The reader's test. Every `[N]` the model is shown beside a claim must be a
    real entry in the list it is shown underneath.
    """
    state = _state(
        40,
        [
            ["https://site35.example/p", "https://site40.example/p"],
            ["https://site2.example/p"],
        ],
    )
    published = _published(state)
    numbers_in_list = {c.index for c in published}

    context = _build_claims_context(state, _index(state))
    cited = {
        int(tok.strip("[],"))
        for line in context.splitlines()
        if line.strip().startswith("Sources:")
        for tok in line.split("Sources:", 1)[1].split()
    }
    assert cited, "no claim cited anything"
    assert cited <= numbers_in_list, (
        f"claims cite {cited - numbers_in_list}, which is not listed"
    )


def test_claims_are_not_numbered_with_the_same_token_as_citations():
    """
    The root cause. While claims were labelled `[1]` and citations were too, the
    model had two meanings for one token in a single prompt.
    """
    state = _state(5, [["https://site1.example/p"]])
    context = _build_claims_context(state, _index(state))

    for line in context.splitlines():
        if line.startswith("Claim"):
            assert not line.startswith("["), (
                f"a claim is still numbered like a citation: {line}"
            )
    assert "Claim 1 [HIGH]:" in context


def test_no_citable_source_is_offered_to_the_model_as_a_raw_url():
    """
    The URLs on the `Sources:` line were what the model copied inline. A source
    the search actually retrieved is now named by number and never by URL.
    """
    state = _state(5, [["https://site1.example/p", "https://site2.example/p"]])
    context = _build_claims_context(state, _index(state))
    assert "https://" not in context, "claims still hand the model raw URLs to copy"


def test_a_url_matching_no_retrieved_source_is_shown_and_labelled():
    """
    Found by adversarial review: reconciling the numbering first dropped any
    `source_urls` entry that was not a byte-exact key of `state.all_sources`.
    `Claim.source_urls` is model output, so a hallucinated URL vanished and the
    claim reached the Writer with no sources at all -- under a prompt that also
    forbids writing URLs inline, so it was written up unsourced. Hiding an
    invented URL is worse than showing it: it is now printed, labelled, and
    explicitly not citable.
    """
    state = _state(2, [["https://site1.example/p", "https://invented.example/x"]])
    context = _build_claims_context(state, _index(state))

    assert "Sources: [1]" in context, "the real source lost its number"
    assert "https://invented.example/x" in context, "an invented URL was hidden"
    assert "do not cite" in context, "the unmatched URL is not marked as uncitable"


@pytest.mark.parametrize(
    "variant",
    [
        "https://site1.example/p/",
        "https://SITE1.example/p",
        "https://site1.example/p#section",
        "  https://site1.example/p  ",
    ],
)
def test_cosmetic_variation_in_a_model_url_still_matches_its_source(variant):
    """
    `Claim.source_urls` is whatever the Analyst emitted, so it arrives with the
    variation any model produces. A claim whose URL differed from the retrieved
    one by a single slash was treated as citing a source nobody fetched.
    """
    state = _state(2, [[variant]])
    context = _build_claims_context(state, _index(state))
    assert "Sources: [1]" in context, f"{variant!r} did not match its source"
    assert "do not cite" not in context, f"{variant!r} was wrongly called unretrieved"


@pytest.mark.parametrize("n_sources", [0, 1, 31])
def test_it_holds_with_no_claims_at_all(n_sources):
    state = _state(n_sources, [])
    published = _published(state)
    assert len(published) == min(n_sources, CITATION_LIST_CAP)
    assert [c.index for c in published] == list(range(1, len(published) + 1))


def test_a_report_with_no_critic_refuses_instead_of_publishing_0_5():
    """
    The quality scores used to fall back to 0.5, 0.5, 0.0 and 0.5, published in
    the same fields and under the same schema_version as real Critic output.
    `contradiction_rate: 0.0` read as "no contradictions were found" when it
    meant "nothing looked".

    The branch is unreachable while the graph runs critic_review before the
    writer, which is why it stayed wrong. It now stops the job and says why.
    """
    from agents.writer_agent import _build_quality_report

    state = _state(3, [["https://site1.example/p"]])
    assert state.critic_output is None

    with pytest.raises(RuntimeError) as excinfo:
        _build_quality_report(state, _build_citations(state))

    message = str(excinfo.value)
    assert "no Critic output" in message
    assert "critic_review" in message, "the error does not say where to look"


def test_the_renderer_lists_every_citation_it_counts():
    """
    The heading used to count `len(citations)` while the loop under it cut to
    `citations[:30]`, so a report carrying more than thirty announced the true
    number and then listed thirty. The heading was the only place the dropped
    sources were mentioned, and a reader counting the list would find it short.

    This is a second cap, one layer below the one in writer_agent. Since the
    published set is chosen there -- keeping every source a claim relies on and
    capping only the extras -- a cap here could only drop evidence that was kept
    deliberately.
    """
    from agents.report_format import render_report_markdown

    n = CITATION_LIST_CAP + 5
    report = {
        "title": "t",
        "citations": [
            {
                "index": i,
                "url": f"https://site{i}.example/p",
                "title": f"T{i}",
                "domain": f"site{i}.example",
                "accessed_date": "2026-12-29",
            }
            for i in range(1, n + 1)
        ],
    }

    markdown = render_report_markdown(report, mode="general")

    assert f"## Citations ({n} sources)" in markdown
    for i in (1, CITATION_LIST_CAP, CITATION_LIST_CAP + 1, n):
        assert f"https://site{i}.example/p" in markdown, (
            f"citation {i} is counted in the heading but not listed"
        )
