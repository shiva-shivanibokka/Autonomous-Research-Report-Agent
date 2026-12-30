"""
The spend guard used to be HTTP-only.

`api/worker.py` took `token_budget`, `max_rounds` and `api_key` as plain
arguments and passed them into the pipeline unchecked, so the bounds declared on
`ReportRequest` applied only to callers who came through FastAPI. Anything that
could enqueue a task -- a second service, a stray script, anyone with the broker
-- set its own budget, and the guard was not in the path at all. It was recorded
in RESULTS.md as accepted-not-fixed: fine for one operator, wrong for a shared
deployment.

The worker now validates through `ReportRequest` itself rather than re-stating
the numbers, so the two entry points cannot drift apart. These tests check the
bound is enforced *before* the pipeline starts, because a job that is going to
be refused must not spend anything first.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

import agents.graph as graph_module
import api.database as database_module
from api.worker import submit_report_job

ROOT = Path(__file__).resolve().parents[2]
LEGAL_QUERY = "What are the key trends in artificial intelligence in 2026?"


@pytest.fixture
def spies(monkeypatch):
    """Record pipeline starts and job writes without touching either."""
    seen: dict[str, list] = {"pipeline": [], "updates": []}

    async def _fake_pipeline(state):
        # Record and return cleanly. An earlier version of this fixture raised
        # to signal "this should not have run", which the worker catches and
        # logs like any pipeline failure -- so both the refused and the allowed
        # case ended up looking identical. The spy records; the test judges.
        seen["pipeline"].append(state)
        state.final_report = {"title": "stub"}
        return state

    monkeypatch.setattr(graph_module, "run_pipeline", _fake_pipeline)
    monkeypatch.setattr(
        database_module,
        "sync_update_job",
        lambda job_id, fields: seen["updates"].append((job_id, fields)),
    )
    return seen


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("token_budget", 2_000_000),  # ten times the cap
        ("token_budget", 1),  # under the floor
        ("max_rounds", 99),
        ("max_rounds", 0),
        ("query", "short"),  # under the minimum length
    ],
)
def test_an_out_of_bounds_job_never_reaches_the_pipeline(field, value, spies):
    kwargs = {
        "job_id": "job-test",
        "query": LEGAL_QUERY,
        "report_mode": "general",
        "max_rounds": 2,
        "token_budget": 80_000,
    }
    kwargs[field] = value

    # The worker's contract on any failure is: record the job as failed, then
    # re-raise so Celery marks the task failed too. So the raise is expected,
    # and what matters is what happened before it.
    with pytest.raises(ValidationError):
        submit_report_job.run(**kwargs)

    assert not spies["pipeline"], f"{field}={value} was allowed to start spending"
    statuses = [f.get("status") for _job, f in spies["updates"]]
    assert "running" not in statuses, (
        f"{field}={value} was marked running before it was validated"
    )
    assert "failed" in statuses, f"{field}={value} did not fail the job"


def test_a_legal_job_is_still_accepted_and_starts(spies):
    """
    The guard has to let real work through, so reaching the pipeline at all is
    the success condition here.
    """
    submit_report_job.run(
        job_id="job-test",
        query=LEGAL_QUERY,
        report_mode="general",
        max_rounds=2,
        token_budget=80_000,
        api_key="sk-test-not-a-real-key",
    )
    assert spies["pipeline"], "a job inside every bound was refused"
    statuses = [f.get("status") for _job, f in spies["updates"]]
    assert "failed" not in statuses, "a legal job was failed"
    state = spies["pipeline"][0]
    assert state.token_budget == 80_000
    assert state.max_rounds == 2


def test_the_worker_and_the_http_path_share_one_declaration_of_the_bounds():
    """
    Not a copy of the numbers. If someone widens the cap on `ReportRequest`,
    both paths must move together -- re-stating 200_000 in worker.py is how
    they drift.
    """
    from agents.schemas import ReportRequest

    source = (ROOT / "api" / "worker.py").read_text(encoding="utf-8")
    assert "ReportRequest(" in source, (
        "the worker no longer validates through the model"
    )
    bounds = {
        str(m)
        for f in ("token_budget", "max_rounds")
        for m in (ReportRequest.model_fields[f].metadata or [])
    }
    assert bounds, "ReportRequest lost its bounds"
    for literal in ("200000", "200_000", "20000", "20_000"):
        assert literal not in source, (
            f"worker.py restates the bound {literal} instead of deferring to "
            "ReportRequest"
        )


def test_a_keyless_job_is_refused_unless_the_fallback_is_opted_into(spies, monkeypatch):
    """
    The second half of the same gap. With no caller key the pipeline falls back
    to the worker's own ANTHROPIC_API_KEY, so a task published straight to the
    broker spent the operator's money without ever meeting the refusal in
    api/main.py.
    """
    monkeypatch.delenv("ALLOW_SERVER_KEY_FALLBACK", raising=False)

    with pytest.raises(RuntimeError, match="no LLM key"):
        submit_report_job.run(
            job_id="job-test",
            query=LEGAL_QUERY,
            report_mode="general",
            max_rounds=2,
            token_budget=80_000,
        )
    assert not spies["pipeline"], "a keyless job started spending"


def test_the_opt_in_still_works_for_whoever_set_it(spies, monkeypatch):
    """The refusal must not break the deliberate single-operator case."""
    monkeypatch.setenv("ALLOW_SERVER_KEY_FALLBACK", "true")

    submit_report_job.run(
        job_id="job-test",
        query=LEGAL_QUERY,
        report_mode="general",
        max_rounds=2,
        token_budget=80_000,
    )
    assert spies["pipeline"], "the deliberate opt-in was refused"


def test_both_entry_points_read_one_declaration_of_the_fallback_rule():
    """
    Neither api/main.py nor api/worker.py may parse the env var itself; the
    truthy spellings are declared once in config/spend.py. Two parsers are how
    one entry point starts saying yes while the other says no.
    """
    for module in ("api/main.py", "api/worker.py"):
        source = (ROOT / module).read_text(encoding="utf-8")
        assert "from config.spend import" in source, f"{module} does not read the rule"
        assert 'os.environ.get("ALLOW_SERVER_KEY_FALLBACK"' not in source, (
            f"{module} parses ALLOW_SERVER_KEY_FALLBACK itself"
        )
