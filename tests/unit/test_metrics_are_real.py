"""
Every declared metric must be written to, and every alert must reference one.

`api/metrics.py` declared sixteen metrics and the product incremented three.
The other thirteen were exported at `/metrics`, scraped on a 15s interval, and
always zero -- which does not read as "not implemented", it reads as a
measurement that nothing is happening. Six of the seven alert rules were keyed
to them, so `LLMCostSpike`, `WorkerQueueBacklog`, `TavilySearchErrors` and
`CriticRejectionRateHigh` could not fire whatever the system did, while
`NoPipelineActivity` fired for ever.

Nothing caught it because a dead metric breaks nothing: it imports, serves and
scrapes exactly like a live one. These two tests are the check that was
missing. They are deliberately source-level -- the alternative is asserting on
a scraped `/metrics` body, which cannot distinguish "zero because idle" from
"zero because nothing writes it", the confusion that caused this in the first
place.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "api" / "metrics.py"
RULES = ROOT / "monitoring" / "alerts" / "research_agent.rules.yml"

_WRITE_METHODS = {"inc", "dec", "set", "observe", "labels", "time", "track_inprogress"}


def _declared() -> dict[str, str]:
    """Python name -> exported Prometheus name, for every metric in metrics.py."""
    tree = ast.parse(METRICS.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        func = node.value.func
        kind = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if kind not in {"Counter", "Gauge", "Histogram", "Summary", "Info", "Enum"}:
            continue
        args = [a.value for a in node.value.args if isinstance(a, ast.Constant)]
        for t in node.targets:
            if isinstance(t, ast.Name) and args:
                out[t.id] = args[0]
    return out


def _product_sources() -> list[Path]:
    """Product code, excluding metrics.py itself, the tests and the harness."""
    skip = {"metrics.py"}
    return [
        p
        for d in ("api", "agents", "config", "scripts", "workers")
        for p in (ROOT / d).rglob("*.py")
        if (ROOT / d).is_dir() and p.name not in skip
    ]


def _written_names() -> set[str]:
    """
    Metric python-names that something outside metrics.py actually writes.

    Two ways to count as written: the product calls a write method on the
    metric directly, or it calls a helper defined in metrics.py that does.
    `ACTIVE_JOBS` is only ever touched through `track_active_jobs` /
    `release_active_job`, so missing the indirect case would condemn a live
    metric -- which is exactly the mistake an earlier pass at this made.
    """
    declared = set(_declared())
    tree = ast.parse(METRICS.read_text(encoding="utf-8"))
    helper_touches: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            touched = {
                n.id
                for n in ast.walk(node)
                if isinstance(n, ast.Name) and n.id in declared
            }
            if touched:
                helper_touches[node.name] = touched

    written: set[str] = set()
    for path in _product_sources():
        try:
            mod = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:  # pragma: no cover - a broken file fails elsewhere
            continue
        for node in ast.walk(mod):
            # METRIC.inc() / METRIC.labels(...).inc()
            if isinstance(node, ast.Attribute) and node.attr in _WRITE_METHODS:
                target = node.value
                while isinstance(target, ast.Call):
                    target = target.func
                    if isinstance(target, ast.Attribute):
                        target = target.value
                if isinstance(target, ast.Name) and target.id in declared:
                    written.add(target.id)
            # helper_that_touches_a_metric()
            if isinstance(node, ast.Name) and node.id in helper_touches:
                written |= helper_touches[node.id]
    return written


def test_every_declared_metric_is_written_to_somewhere():
    declared = _declared()
    assert declared, "no metrics parsed — has api/metrics.py moved?"
    written = _written_names()
    dead = sorted(declared[name] for name in declared if name not in written)
    assert not dead, (
        "declared but never incremented, so permanently zero at /metrics: "
        f"{dead}. Delete them, or add the code that writes them in this commit."
    )


def _alert_metrics() -> dict[str, set[str]]:
    """alert name -> Prometheus metric names mentioned in its expression."""
    text = RULES.read_text(encoding="utf-8")
    out: dict[str, set[str]] = {}
    current = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- alert:"):
            current = stripped.split(":", 1)[1].strip()
            out.setdefault(current, set())
        elif stripped.startswith("expr:") and current:
            # Only expr lines: the comments in this file deliberately name the
            # deleted metrics, and matching those would fail the test.
            out[current] |= set(re.findall(r"\bresearch_[a-z0-9_]+", stripped))
    return out


def _expr_of(alert: str) -> str:
    """The raw expression line for one alert, comments excluded."""
    text = RULES.read_text(encoding="utf-8")
    current = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- alert:"):
            current = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("expr:") and current == alert:
            return stripped
    return ""


def test_every_alert_fires_on_a_metric_that_exists():
    exported = set(_declared().values())
    alerts = _alert_metrics()
    assert alerts, "no alert rules parsed — has the rules file moved?"
    broken = {
        alert: sorted(used - exported)
        for alert, used in alerts.items()
        if used - exported
    }
    assert not broken, (
        "alert rules reference metrics the product does not export, so they can "
        f"never fire: {broken}"
    )
    for alert, used in alerts.items():
        assert used, f"{alert} has no metric in its expression"


def test_no_alert_selects_a_quantile_label_on_a_histogram():
    """
    `ReportGenerationSlow` read `research_report_duration_seconds{quantile="0.95"}`.
    A Histogram never emits a `quantile` label -- that is a Summary's output --
    so the selector matched no series and the rule was inert even on the days
    the metric had been written to. Two independent faults in one expression,
    which is why this checks the shape as well as the name.
    """
    offenders = {
        alert: sorted(used)
        for alert, used in _alert_metrics().items()
        if "quantile" in _expr_of(alert)
    }
    assert not offenders, (
        "a quantile label selects nothing on a Histogram; use histogram_quantile() "
        f"over the _bucket series instead: {offenders}"
    )
