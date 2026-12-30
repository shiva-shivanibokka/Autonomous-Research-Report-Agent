"""
Prometheus metrics for the research pipeline.

Everything defined here is incremented somewhere in the product. That is the
whole rule of this file, and it is enforced by
`tests/unit/test_metrics_are_real.py`.

Thirteen of the sixteen metrics this module used to define were never written
to by anything: `research_report_completions_total`,
`research_report_duration_seconds`, `research_agent_duration_seconds`,
`research_llm_call_duration_seconds`, `research_llm_tokens_total`,
`research_llm_cost_usd_total`, `research_report_quality_score`,
`research_critic_rejections_total`, `research_fact_check_verdicts_total`,
`research_pipeline_rounds`, `research_pages_scraped_total`,
`research_scrape_errors_total` and `research_queue_depth`. They were declared,
exported at `/metrics`, scraped, and always zero.

A metric that is always zero is worse than a missing one. It reads as a real
observation of nothing happening, and six of the seven alert rules were keyed
to these, so `LLMCostSpike`, `WorkerQueueBacklog`, `TavilySearchErrors` and
`CriticRejectionRateHigh` could never fire whatever the system did, while
`NoPipelineActivity` -- `rate(completions[1h]) == 0` -- was permanently true.
An alert that cannot fire is a promise of cover that does not exist.

They were deleted rather than wired up: wiring thirteen metrics through the
pipeline is a feature, and leaving them declared in the meantime is the part
that actively misleads. The pipeline already records duration, tokens, cost,
quality and rounds in `ResearchState` and the per-run telemetry, so the data
exists if someone wants to export it -- add the metric back in the same commit
that increments it.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge

# ---------------------------------------------------------------------------
# Request / job counters
# ---------------------------------------------------------------------------

REPORT_REQUESTS = Counter(
    "research_report_requests_total",
    "Total number of report generation requests",
    ["mode"],  # competitive_intelligence, investment_thesis, etc.
)

REPORT_ERRORS = Counter(
    "research_report_errors_total",
    "Total number of failed report generations",
)

# ---------------------------------------------------------------------------
# System gauges
# ---------------------------------------------------------------------------

ACTIVE_JOBS = Gauge(
    "research_active_jobs",
    "Number of currently running research jobs",
)


def track_active_jobs():
    """Increment active job counter when a new job starts."""
    ACTIVE_JOBS.inc()


def release_active_job():
    """
    Decrement the active job counter when a job completes.

    For a long time nothing called this, so `research_active_jobs` was a count
    of every job ever submitted -- the one number a capacity dashboard or an
    autoscaler reads. `/health` computed the real figure from the task set and
    quietly disagreed with it.
    """
    ACTIVE_JOBS.dec()
