#!/usr/bin/env python3
"""
After an edit, say whether a PUBLISHED field is fed straight from model output.

Read that sentence literally, because the first version of this project's other
hook did not. It reports one thing: a keyword argument of a published model --
CriticAgentOutput(...) or QualityReport(...) -- whose value is an attribute of
the parsed LLM response (`result.<field>`, or a `.get(...)` off it). That is a
language model's answer arriving in a field a reader will read as a measurement.

What it catches: `contradiction_rate=result.contradiction_rate`, and the same
shape under any alias the response is bound to in that function.

What it does NOT catch, and this is the likelier real regression:

    -  computed_contradiction = contradiction_rate(all_claims)
    +  computed_contradiction = 0.42

A counted field whose counting function is wrong passes this hook completely.
`contradiction_rate()` returning a constant is invisible here and fails
tests/unit/test_regressions.py instead. The hook makes you look; the tests
decide. It also says nothing about api/ or the frontend: by then the value has
already been published.

Allowed passthroughs live in known-passthroughs.json, each with a reason.
coverage_score is there on purpose -- "are the sub-questions well answered" is a
judgement, and the UI labels it as the model's.

Exit 2 so the message reaches the agent rather than the void.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

WATCHED = ("agents/critic_agent.py", "agents/writer_agent.py")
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
        if not (
            isinstance(inner, ast.Call)
            and _callee(inner).endswith("call_llm_structured")
        ):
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
            if _root_name(value) not in aliases:
                continue
            for target in targets:
                if isinstance(target, ast.Name) and target.id not in aliases:
                    aliases.add(target.id)
                    changed = True
    return aliases


def _callee(call: ast.Call) -> str:
    node = call.func
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _root_name(node: ast.expr) -> str | None:
    """The leftmost Name of an attribute chain: result.x.y -> 'result'."""
    while isinstance(node, ast.Attribute):
        node = node.value
    if isinstance(node, ast.Call):
        return _root_name(node.func)
    return node.id if isinstance(node, ast.Name) else None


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
                if kw.arg is None:
                    continue
                if _root_name(kw.value) in aliases:
                    found.append((kw.lineno, kw.arg, ast.unparse(kw.value)))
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
