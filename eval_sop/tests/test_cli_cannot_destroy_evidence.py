"""
`python -m eval_sop.score --help` used to overwrite the study's own results.

The dispatch was `if argv[0] == "judge" ... elif "support" ... else: analyze()`,
so every argv that was not exactly one of two words fell through to the single
branch that rewrites git-tracked evidence: a typo, `--canary` on its own, and
`--help` above all. Asking the program how to use it destroyed the thing it
measures. With no arguments at all it raised IndexError on `argv[0]` first.

`analyze` is stubbed in every test here. A test that proves a destructive path
is closed must not take the path to find out.
"""

from __future__ import annotations

import pytest

from eval_sop import score


@pytest.fixture(autouse=True)
def _never_really_analyze(monkeypatch):
    """Fail loudly instead of rewriting eval_sop/results/."""
    called: list[str] = []

    def _boom():
        called.append("analyze")
        raise AssertionError(
            "analyze() was reached: this rewrites git-tracked evidence in "
            "eval_sop/results/, and no test may call it"
        )

    async def _noop() -> None:
        return None

    monkeypatch.setattr(score, "analyze", _boom)
    monkeypatch.setattr(score, "support_nli", lambda: None)
    # A real coroutine, so the module's own `asyncio.run(judge_all())` runs as
    # written. Stubbing `judge_all` with a plain lambda meant `asyncio.run` got
    # a None and raised, which an earlier version of this fixture papered over
    # by patching `score.asyncio.run` -- but `score.asyncio` IS the stdlib
    # module, so that replaced `asyncio.run` for every other test in the process
    # for the duration.
    monkeypatch.setattr(score, "judge_all", _noop)

    # score sets RUNS/RES/JUDGED as module globals, so a test that dispatches
    # with --canary leaves the next one pointed at results_canary/. Restoring
    # them keeps these tests independent of the order they run in.
    before = (score.RUNS, score.RES, score.JUDGED)
    yield called
    score.RUNS, score.RES, score.JUDGED = before


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param([], id="no-arguments"),
        pytest.param(["--canary"], id="canary-with-no-subcommand"),
        pytest.param(["analize"], id="typo"),
        pytest.param(["analyse"], id="british-spelling"),
        pytest.param(["--dry-run"], id="unknown-flag"),
        pytest.param(["judge", "analyze"], id="two-subcommands"),
        pytest.param(["ANALYZE"], id="wrong-case"),
    ],
)
def test_no_stray_argument_rewrites_the_evidence(argv, capsys):
    code = score.main(argv)
    assert code == 2, f"{argv} was accepted"
    err = capsys.readouterr().err
    assert "judge|support|analyze" in err, "the refusal does not say what is allowed"


@pytest.mark.parametrize("flag", ["--help", "-h", "help"])
def test_asking_for_usage_prints_usage_and_changes_nothing(flag, capsys):
    """
    The one that actually happened. It must exit 0 -- a help request is not an
    error -- and it must say that analyze rewrites tracked files, because the
    usage text is where a reader finds that out before running it.
    """
    assert score.main([flag]) == 0
    out = capsys.readouterr().out
    assert "usage:" in out
    assert "REWRITES" in out, "usage must warn that analyze overwrites results/"


def test_the_two_safe_subcommands_still_dispatch():
    assert score.main(["judge"]) == 0
    assert score.main(["support"]) == 0
    assert score.main(["support", "--canary"]) == 0


def test_canary_redirects_every_path_away_from_the_real_results():
    """
    --canary must move RUNS, RES and JUDGED together. Moving only some is how a
    canary check would read canary runs and write over the real results.
    """
    score.main(["support", "--canary"])
    assert score.RES.name == "results_canary"
    assert score.RUNS.name == "canary_runs"
    assert score.JUDGED.parent == score.RES

    score.main(["support"])
    assert score.RES.name == "results"
    assert score.RUNS.name == "runs"
    assert score.JUDGED.parent == score.RES
