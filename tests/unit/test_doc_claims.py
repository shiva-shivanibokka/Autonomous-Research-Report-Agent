"""
Pin the test counts written in README.md and CLAUDE.md to the real ones.

Both documents state how many tests this project has, in several places. Those
numbers were wrong twice before anyone noticed: `tests/` was documented as 83
and then as 87 while the suite had grown past both, and the harness was once
described as a subset of the product suite when the two share no files.

A number in prose has no way to go stale loudly. This gives it one.

The counts are collected in a subprocess rather than from the running session,
because pytest cannot ask itself how many tests another path holds without
collecting it, and collecting inside a running suite changes what is being
measured.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _collect(path: str) -> int:
    """How many tests pytest actually collects under `path`."""
    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell, path is a literal
        [sys.executable, "-m", "pytest", path, "-q", "--collect-only"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=600,
    )
    match = re.search(r"(\d+) tests? collected", proc.stdout)
    assert match, (
        f"could not read a collection count for {path!r}.\n"
        f"stdout tail:\n{proc.stdout[-2000:]}\nstderr tail:\n{proc.stderr[-2000:]}"
    )
    return int(match.group(1))


@pytest.fixture(scope="module")
def counts() -> dict[str, int]:
    product = _collect("tests")
    harness = _collect("eval_sop/tests")
    return {
        "product": product,
        "harness": harness,
        "total": product + harness,
        "unit": _collect("tests/unit"),
        "integration": _collect("tests/integration"),
    }


def _read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def test_the_readme_states_the_counts_it_can_be_checked_against(counts):
    readme = _read("README.md")
    expected = [
        f"**{counts['total']} tests in two independent suites**",
        f"{counts['product']} in `tests/`",
        f"{counts['harness']} in `eval_sop/tests`",
        f"# both ({counts['product']} tests)",
        f"a SEPARATE {counts['harness']} tests",
        f"{counts['product']} tests ({counts['unit']} unit + {counts['integration']} integration)",
    ]
    missing = [phrase for phrase in expected if phrase not in readme]
    assert not missing, (
        "README.md no longer states the real counts "
        f"(product={counts['product']}, harness={counts['harness']}, "
        f"total={counts['total']}, unit={counts['unit']}, "
        f"integration={counts['integration']}). Missing: {missing}"
    )


def test_claude_md_states_the_counts_too(counts):
    claude = _read("CLAUDE.md")
    expected = [
        f"`tests/` — {counts['product']} tests",
        f"`eval_sop/tests/` — {counts['harness']} more",
        f"pytest tests               # {counts['product']}",
        f"pytest eval_sop/tests      # {counts['harness']}",
        f"pytest                     # both, {counts['total']}",
    ]
    missing = [phrase for phrase in expected if phrase not in claude]
    assert not missing, (
        f"CLAUDE.md no longer states the real counts. Missing: {missing}"
    )


def test_the_two_suites_really_do_share_no_files(counts):
    """
    README and CLAUDE.md both call the suites independent, and the total is
    stated as a sum. Both claims are false if a file is collected twice.
    """
    product = {p.resolve() for p in (REPO / "tests").rglob("test_*.py")}
    harness = {p.resolve() for p in (REPO / "eval_sop" / "tests").rglob("test_*.py")}
    assert product and harness
    assert not (product & harness), "the suites overlap, so the total is not a sum"
    assert counts["total"] == counts["product"] + counts["harness"]
