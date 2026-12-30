"""Finds changes that delete or weaken existing tests. Adding tests is always fine.

Python files are compared by syntax tree: every existing test, fixture and helper must
still be there with the same code; asserts and parametrize cases may be added to it.
In other files every existing line must still be there. This is a comparison, not a
proof: it cannot see a new conftest.py or helper module that changes how tests behave.
"""

from __future__ import annotations

import ast
import re
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import PurePosixPath

_TEST_NAME = re.compile(r"(test_.*|.*_test|.*\.test|.*\.spec|conftest)\.[^.]+")
_TEST_DIRS = {"tests", "__tests__"}  # not "test" or "testing", which are also names of ordinary packages
_SWITCHES = {"pytestmark", "__test__", "collect_ignore", "collect_ignore_glob"}  # turn off whole files

_Function = (ast.FunctionDef, ast.AsyncFunctionDef)
_Definition = (*_Function, ast.ClassDef)


def is_test_file(path: str) -> bool:
    parts = PurePosixPath(path)
    return bool(_TEST_NAME.fullmatch(parts.name)) or not _TEST_DIRS.isdisjoint(parts.parts[:-1])


def weakened(path: str, before: bytes, after: bytes) -> list[str]:
    """What an edit to an existing test file removed or changed, one short text each."""
    if path.endswith(".py") and (old := _parse(before)) is not None:
        new = _parse(after)
        return ["it is no longer valid Python"] if new is None else _compare(old.body, new.body, "")
    if not _is_subsequence(_lines(before), _lines(after), lambda a, b: a == b):
        return ["existing lines were removed or changed"]
    return []


def _parse(source: bytes) -> ast.Module | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _lines(data: bytes) -> list[bytes]:
    return [line.rstrip(b" \t\r,") for line in data.rstrip().split(b"\n")]


def _compare(old: Sequence[ast.stmt], new: Sequence[ast.stmt], scope: str) -> list[str]:
    """Compare the statements of a module or class."""
    problems = []
    # Python uses the last definition of a name, so a later one replaces an existing test.
    old_defs = {s.name: s for s in old if isinstance(s, _Definition)}
    new_defs = {s.name: s for s in new if isinstance(s, _Definition)}
    for name, before in old_defs.items():
        after = new_defs.get(name)
        if after is None:
            problems.append(f"{scope}{name} was removed")
        elif isinstance(before, ast.ClassDef) and isinstance(after, ast.ClassDef):
            if _dump([*before.bases, *before.keywords, *before.decorator_list]) != _dump(
                [*after.bases, *after.keywords, *after.decorator_list]
            ):
                problems.append(f"{scope}{name} was changed")
            problems += _compare(before.body, after.body, f"{scope}{name}.")
        elif not _same_function(before, after):
            problems.append(f"{scope}{name} was changed")

    old_rest, new_rest = _other_statements(old), _other_statements(new)
    kept = Counter(ast.dump(s) for s in new_rest)
    for statement in old_rest:
        kept[ast.dump(statement)] -= 1
        # A missing import cannot go unnoticed: the tests that use it fail.
        if kept[ast.dump(statement)] < 0 and not isinstance(statement, (ast.Import, ast.ImportFrom)):
            problems.append(f"{scope}`{_short(statement)}` was removed or changed")

    known = {name: source for s in old_rest for name, source in _bindings(s)}
    old_dumps = {ast.dump(s) for s in old_rest}
    for statement in new_rest:
        if ast.dump(statement) in old_dumps:
            continue
        for name, source in _bindings(statement):
            if name in _SWITCHES:
                problems.append(f"{scope}{name} was added")
            elif name in old_defs or known.get(name, source) != source:
                problems.append(f"{scope}{name} was given another value")
    problems += [f"{scope}{name} was given another value" for name in new_defs if name in known and name not in old_defs]
    return list(dict.fromkeys(problems))


def _other_statements(body: Sequence[ast.stmt]) -> list[ast.stmt]:
    return [s for s in _without_docstring(body) if not isinstance(s, (*_Definition, ast.Pass))]


def _without_docstring(body: Sequence[ast.stmt]) -> Sequence[ast.stmt]:
    first = body[0] if body else None
    is_text = isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
    return body[1:] if is_text else body


def _bindings(statement: ast.stmt) -> Iterable[tuple[str, str]]:
    """Names the statement sets, each with a text that says to what."""
    for node in ast.walk(statement):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.partition(".")[0]
                yield (alias.asname, alias.name) if alias.asname else (top, top)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                yield alias.asname or alias.name, f"{'.' * node.level}{node.module or ''}:{alias.name}"
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            yield node.id, ast.dump(statement)


def _same_function(old: ast.stmt, new: ast.stmt) -> bool:
    if type(old) is not type(new) or not isinstance(old, _Function) or not isinstance(new, _Function):
        return False
    return (
        ast.dump(old.args) == ast.dump(new.args)
        and len(old.decorator_list) == len(new.decorator_list)
        and all(map(_same_decorator, old.decorator_list, new.decorator_list))
        and _is_subsequence(
            _without_docstring(old.body), _without_docstring(new.body), _same, extra=lambda s: isinstance(s, ast.Assert)
        )
    )


def _same_decorator(old: ast.expr, new: ast.expr) -> bool:
    if _same(old, new):
        return True
    if not all(
        isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "parametrize"
        and len(d.args) >= 2 and isinstance(d.args[1], (ast.List, ast.Tuple))
        for d in (old, new)
    ):
        return False
    return (
        _dump([old.func, old.args[0], *old.args[2:], *old.keywords])
        == _dump([new.func, new.args[0], *new.args[2:], *new.keywords])
        and _is_subsequence(old.args[1].elts, new.args[1].elts, _same)
    )


def _is_subsequence(old: Sequence, new: Sequence, same: Callable, extra: Callable = lambda item: True) -> bool:
    """Whether new is old with nothing but `extra` items added."""
    position = 0
    for item in new:
        if position < len(old) and same(old[position], item):
            position += 1
        elif not extra(item):
            return False
    return position == len(old)


def _same(old: ast.AST, new: ast.AST) -> bool:
    return ast.dump(old) == ast.dump(new)


def _dump(nodes: Iterable[ast.AST]) -> list[str]:
    return [ast.dump(node) for node in nodes]


def _short(statement: ast.stmt) -> str:
    line = ast.unparse(statement).partition("\n")[0]
    return line if len(line) <= 80 else line[:80] + "..."
