#!/usr/bin/env python3
"""
After an edit, say whether a PUBLISHED field is fed straight from model output.

Read that sentence literally, because the first version of this project's other
hook did not. It reports one thing: a keyword argument of a published model --
CriticAgentOutput(...) or QualityReport(...) -- whose value is an attribute of
the parsed LLM response (`result.<field>`, or a `.get(...)` off it). That is a
language model's answer arriving in a field a reader will read as a measurement.

What it catches: the model's answer carried into a published field, however it
is dressed -- directly, through a chain of locals, a tuple unpack, a type
conversion, a ternary, arithmetic with a constant, a subscript off
model_dump(), or a ** expansion of a mapping built from it. Every one of those
was planted and is killed. Both parse paths are watched (PARSERS below).

What it does NOT catch:

    -  def build(r): return CriticAgentOutput(rate=r.contradiction_rate)
       ...
       return build(result)

Construction inside a helper, with the response passed as an argument. The scan
is per-function and does not follow calls, so the alias never reaches the
constructor's own function. Keeping the construction beside the call that
produced the answer is the convention here, and this is the reason for it.

Nor, and this is the likelier real regression:

    -  computed_contradiction = contradiction_rate(all_claims)
    +  computed_contradiction = 0.42

A counted field whose counting function is wrong passes this hook completely.
`contradiction_rate()` returning a constant is invisible here and fails
tests/unit/test_regressions.py instead. The hook makes you look; the tests
decide. It also says nothing about api/ or the frontend: by then the value has
already been published.

Deliberately silent, too, on a value the code COMPUTES from the one approved
judgement: `overall_quality(coverage, diversity)` mentions a model value but the
arithmetic is the code's own. An earlier version reported those, which would
have taught the reader to allowlist a computed field -- the exact habit this
hook exists to break. _carries() draws that line.

Allowed passthroughs live in known-passthroughs.json, each with a reason.
coverage_score is there on purpose: what fraction of the sub-questions are
well-answered is a judgement, and the UI labels it as the model's.

Exit 2 so the message reaches the agent rather than the void.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

WATCHED = ("agents/critic_agent.py", "agents/writer_agent.py")
# How a parsed model answer enters a function. critic_agent.py uses
# call_llm_structured; writer_agent.py uses call_llm + extract_json. Watching
# only the first meant the writer leg -- which is where QualityReport is
# actually built -- could never fire, so QualityReport below was decorative.
PARSERS = frozenset({"call_llm_structured", "extract_json"})
PUBLISHED_MODELS = frozenset({"CriticAgentOutput", "QualityReport"})
BASELINE = Path(__file__).with_name("known-passthroughs.json")


def _response_aliases(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """
    Names in this function bound to a parsed model response.

    `call_llm_structured` returns (parsed, in, out, cost), so the parsed object
    is whatever the first element of that tuple was named -- usually `result`,
    but the point of looking is not to assume it.
    """
    aliases: set[str] = set()
    for node in ast.walk(func):
        value = None
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            value, targets = node.value, list(node.targets)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            value, targets = node.value, [node.target]
        if value is None:
            continue
        inner = value.value if isinstance(value, ast.Await) else value
        if not (isinstance(inner, ast.Call) and _callee(inner) in PARSERS):
            continue
        for target in targets:
            if isinstance(target, ast.Tuple) and target.elts:
                first = target.elts[0]
                if isinstance(first, ast.Name):
                    aliases.add(first.id)
            elif isinstance(target, ast.Name):
                aliases.add(target.id)

    # Then follow the value through local variables. Without this,
    # `coverage = result.coverage_score` followed by `coverage_score=coverage`
    # defeats the whole check -- which is not hypothetical: that is exactly how
    # critic_agent.py is written, and the first version of this hook reported
    # the entry as stale rather than reporting the passthrough.
    #
    # Repeat to a fixed point so a chain of locals is followed too.
    changed = True
    while changed:
        changed = False
        for node in ast.walk(func):
            if isinstance(node, ast.Assign):
                value, targets = node.value, list(node.targets)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                value, targets = node.value, [node.target]
            else:
                continue
            if not _carries(value, aliases):
                continue  # computed from a model value is not carrying one
            for target in targets:
                for name in _bound_names(target):
                    if name not in aliases:
                        aliases.add(name)
                        changed = True
    return aliases


def _bound_names(target: ast.expr) -> list[str]:
    """Every plain name this target binds, tuple unpacking included."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for elt in target.elts for n in _bound_names(elt)]
    if isinstance(target, ast.Starred):
        return _bound_names(target.value)
    return []


def _callee(call: ast.Call) -> str:
    node = call.func
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


# Calls that hand back the same value in another type. Wrapping a model's
# answer in one of these does not make it a measurement.
PURE = frozenset({"float", "int", "str", "bool", "round", "abs", "Decimal"})


def _carries(node: ast.expr, aliases: set[str]) -> bool:
    """
    Does this expression CARRY a model answer, rather than compute with one?

    Two mistakes sit on either side of this line, and the hook made both before
    it was probed.

    Matching only the root of an attribute chain missed every wrapper around a
    model value -- float(...), a ternary, arithmetic, a subscript off
    model_dump(), a ** expansion. Each publishes the model's answer intact.

    Matching an alias ANYWHERE in the expression then went too far the other
    way: `overall_quality(coverage, computed_diversity)` mentions `coverage`,
    which came from the model, but the arithmetic is the code's own and the
    result is a measurement. Reporting it would teach the reader to allowlist a
    computed field, which is the habit this hook exists to break.

    So: an expression carries a model answer when every plain name in it is
    either an alias or a type conversion. The moment another variable or
    function joins in, the code is computing, and the tests judge that instead.
    """
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    if not names & aliases:
        return False
    return not (names - aliases - PURE)


def passthroughs(source: str) -> list[tuple[int, str, str]]:
    """(line, published field, the expression it came from)."""
    found: list[tuple[int, str, str]] = []
    tree = ast.parse(source)
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        aliases = _response_aliases(func)
        if not aliases:
            continue
        for node in ast.walk(func):
            if not (isinstance(node, ast.Call) and _callee(node) in PUBLISHED_MODELS):
                continue
            for kw in node.keywords:
                if not _carries(kw.value, aliases):
                    continue
                # kw.arg is None for `**mapping`: every field it carries is
                # published, so name it rather than skip it.
                field = kw.arg if kw.arg is not None else "** (every field)"
                found.append((kw.lineno, field, ast.unparse(kw.value)))
    return found


def main() -> int:
    try:
        json.load(sys.stdin)
    except Exception:  # noqa: BLE001, S110 - a hook must never fail on its payload
        # Anything at all on stdin is acceptable, including nothing. The scan
        # below reads the files directly and is its own gate, so a malformed or
        # absent payload must not stop it -- the other hook in this project
        # family returned 0 on exactly that confusion and said nothing about a
        # planted leak.
        pass

    repo = Path(__file__).resolve().parents[2]

    if not BASELINE.exists():
        print(
            f"{BASELINE.name} is missing. It records which published fields may "
            "come straight from the model, and why. Restore it rather than "
            "deleting it: without it this hook cannot tell a deliberate "
            "passthrough from a new one.",
            file=sys.stderr,
        )
        return 2
    try:
        allowed = json.loads(BASELINE.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - any unreadable baseline must be loud
        print(f"{BASELINE.name} does not parse: {exc}", file=sys.stderr)
        return 2
    reasons = {k: v for k, v in allowed.items() if not k.startswith("_")}

    problems: list[str] = []
    unreadable: list[str] = []
    seen: set[str] = set()

    for rel in WATCHED:
        path = repo / rel
        if not path.exists():
            unreadable.append(f"{rel}: not found")
            continue
        try:
            hits = passthroughs(path.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            unreadable.append(f"{rel}: does not parse ({exc})")
            continue
        for line, field, expr in hits:
            key = f"{rel}::{field}"
            seen.add(key)
            if key not in reasons:
                problems.append(f"  {rel}:{line}  {field}={expr}")

    stale = [k for k in reasons if k not in seen]

    if problems:
        print(
            "A published field is being fed straight from the model's answer:\n"
            + "\n".join(problems)
            + "\n\nIf it is arithmetic over data the pipeline already holds, count it"
            "\n(see .claude/skills/check-a-quality-number). If it is genuinely a"
            "\njudgement, add it to .claude/hooks/known-passthroughs.json with a"
            "\nreason, and label it as the model's where it is displayed.",
            file=sys.stderr,
        )
    if unreadable:
        print("Could not check:\n  " + "\n  ".join(unreadable), file=sys.stderr)
    if stale:
        print(
            "known-passthroughs.json allows fields that no longer pass through: "
            + ", ".join(sorted(stale))
            + ".\nRemove them, or the next field at that key is pre-approved.",
            file=sys.stderr,
        )

    return 2 if (problems or unreadable or stale) else 0


if __name__ == "__main__":
    sys.exit(main())
