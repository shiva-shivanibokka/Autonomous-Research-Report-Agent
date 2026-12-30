"""
Celery worker — runs the LangGraph research pipeline asynchronously.

The FastAPI endpoint submits a job to the Redis queue and returns immediately.
This worker picks it up and executes the full multi-agent pipeline.
"""

from __future__ import annotations

import asyncio
import os
import time
from datetime import UTC, datetime

import structlog
from celery import Celery

from config.logging import setup_logging
from config.spend import allow_server_key_fallback

log = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Celery app — broker and result backend both use Redis
# ---------------------------------------------------------------------------
REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")

celery_app = Celery(
    "research_worker",
    broker=REDIS_URL,
    backend=REDIS_URL,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,  # re-queue on worker crash
    worker_prefetch_multiplier=1,  # one task at a time per worker
    task_soft_time_limit=900,  # 15 min soft limit
    task_time_limit=1200,  # 20 min hard limit
    task_max_retries=2,
    task_default_retry_delay=30,
)


@celery_app.task(
    bind=True,
    name="research_worker.submit_report_job",
    max_retries=2,
    default_retry_delay=30,
)
def submit_report_job(
    self,
    *,
    job_id: str,
    query: str,
    report_mode: str,
    max_rounds: int,
    token_budget: int,
    provider: str = "anthropic",
    model: str = "claude-sonnet-4-5",
    api_key: str | None = None,
):
    """
    Celery task: Execute the full research pipeline for a job.
    Uses asyncio.run() to run the async LangGraph pipeline synchronously.
    """
    setup_logging()

    log.info("worker_task_start", job_id=job_id, query=query[:80])
    t0 = time.perf_counter()

    # Import here to avoid circular imports at module load time
    from agents.graph import run_pipeline
    from agents.schemas import ReportMode, ReportRequest, ResearchState
    from api.database import sync_update_job

    try:
        # The same bounds the HTTP caller is held to, enforced here as well.
        #
        # These parameters used to arrive as plain arguments with no check of
        # their own, so anything that could enqueue a task -- a second service,
        # a stray script, anyone with the broker -- set its own token_budget and
        # max_rounds and the spend guard was simply not in the path. Validating
        # through ReportRequest rather than re-stating the numbers means the two
        # entry points cannot drift: there is one declaration of what a legal
        # job is, in agents/schemas.py.
        #
        # The per-IP rate limit is genuinely HTTP-only and stays that way; a
        # queue consumer has no caller IP to count. What is closed here is the
        # budget, which is the part that costs money.
        ReportRequest(
            query=query,
            report_mode=ReportMode(report_mode),
            max_rounds=max_rounds,
            token_budget=token_budget,
            provider=provider,
            model=model,
            api_key=api_key,
        )

        # The keyless refusal, which also used to live only in the HTTP layer.
        #
        # With no caller-supplied key the pipeline's client falls back to the
        # worker process's own ANTHROPIC_API_KEY, so a task published straight to
        # the broker spent the operator's money without ever meeting the refusal
        # at api/main.py. Reaching the broker already implies being able to run
        # arbitrary tasks, so this is a depth measure rather than a boundary --
        # but it costs one comparison and it means the two entry points answer
        # the same question the same way.
        if not api_key and not allow_server_key_fallback():
            raise RuntimeError(
                "This job carries no LLM key and ALLOW_SERVER_KEY_FALLBACK is "
                "not set, so it would spend against the worker's own key. "
                "Supply a key with the job, or opt in deliberately."
            )

        # Mark job as running
        sync_update_job(
            job_id, {"status": "running", "celery_task_id": self.request.id}
        )

        # Build initial state. provider/model/api_key drive the BYOK LLM client;
        # api_key lives only in memory here and is never written to the DB.
        state = ResearchState(
            job_id=job_id,
            query=query,
            report_mode=ReportMode(report_mode),
            max_rounds=max_rounds,
            token_budget=token_budget,
            provider=provider,
            model=model,
            api_key=api_key,
        )

        # Run the async pipeline
        final_state = asyncio.run(run_pipeline(state))

        duration = time.perf_counter() - t0

        if final_state.fatal_error:
            raise RuntimeError(final_state.fatal_error)

        # Persist completed job
        sync_update_job(
            job_id,
            {
                "status": "completed",
                "report": final_state.final_report,
                "tokens_used": final_state.tokens_used_total,
                "cost_usd": final_state.cost_usd_total,
                "current_round": final_state.current_round,
                "activity_log": [
                    e.model_dump(mode="json") for e in final_state.activity_log
                ],
                "duration_seconds": duration,
                "completed_at": datetime.now(UTC),
            },
        )

        log.info(
            "worker_task_complete",
            job_id=job_id,
            duration=round(duration, 2),
            tokens=final_state.tokens_used_total,
            cost=round(final_state.cost_usd_total, 4),
        )

    except Exception as exc:
        duration = time.perf_counter() - t0
        log.error(
            "worker_task_failed",
            job_id=job_id,
            error=str(exc),
            duration=round(duration, 2),
        )

        sync_update_job(
            job_id,
            {
                "status": "failed",
                "error": str(exc)[:500],
                "duration_seconds": duration,
                "completed_at": datetime.now(UTC),
            },
        )

        # Retry on transient errors
        if "RateLimitError" in str(type(exc).__name__) or "ConnectionError" in str(
            type(exc).__name__
        ):
            raise self.retry(exc=exc, countdown=30) from exc

        raise
