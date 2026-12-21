"""Every global name a module reads must be bound in that module.

The GPU entry points (lifecycle, train, evaluate) are not exercised by the CPU
suite, so a missing import there only surfaces after a Primus job has loaded a
9B checkpoint. This resolves names statically instead.
"""
import ast
import builtins
import symtable
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
MODULE_GLOBALS = {"__file__", "__name__", "__doc__", "__package__", "__spec__",
                  "__loader__", "__builtins__", "__debug__"}


def _bound_at_module_scope(tree):
    names = set()

    def visit(statements):
        for node in statements:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
                continue
            for child in ast.walk(node):
                if isinstance(child, (ast.Import, ast.ImportFrom)):
                    names.update((alias.asname or alias.name).split(".")[0]
                                 for alias in child.names)
                elif isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
                    names.add(child.id)
                elif isinstance(child, ast.ExceptHandler) and child.name:
                    names.add(child.name)
                elif isinstance(child, ast.Global):
                    names.update(child.names)

    visit(tree.body)
    return names


def _read_globals(table, out):
    for symbol in table.get_symbols():
        if symbol.is_global() and not symbol.is_assigned():
            out.add(symbol.get_name())
    for child in table.get_children():
        _read_globals(child, out)


def _modules():
    return sorted(p for p in PACKAGE.glob("*.py") if p.name != "__init__.py")


@pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
def test_module_reads_only_bound_globals(path):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
           for n in ast.walk(tree)):
        pytest.skip("star import binds names statically unknown")
    read = set()
    _read_globals(symtable.symtable(source, str(path), "exec"), read)
    missing = read - _bound_at_module_scope(tree) - set(dir(builtins)) - MODULE_GLOBALS
    assert not missing, f"{path.name} reads unbound globals: {sorted(missing)}"