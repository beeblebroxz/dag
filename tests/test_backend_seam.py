"""The rest of the package reaches the core only through dag._backend.

mypy checks the other half: the modules below hold the manager as a
``CoreBackend``, so using anything the interface does not declare is a type
error, and ``dag/_backend.py`` asserts that the Python core provides it all.
"""

import ast
import os
import subprocess
import sys

import pytest

import dag
from dag import _backend, _pycore

PACKAGE = os.path.dirname(os.path.abspath(dag.__file__))
REPO = os.path.dirname(PACKAGE)

# Modules that are the core, or define its interface.
CORE_MODULES = {"_pycore.py", "_backend.py"}


def _outside_modules():
    for folder, _dirs, files in os.walk(PACKAGE):
        for name in sorted(files):
            if name.endswith(".py") and name not in CORE_MODULES:
                yield os.path.join(folder, name)


def _core_private_names():
    """Every private name the Python core defines: module globals,
    attributes of the manager and of a scenario, and a node's slots."""
    dag.reset()
    manager = _pycore.DagManager.get_instance()
    names = set(vars(_pycore))
    names.update(dir(manager))
    names.update(vars(_pycore.Scenario()))
    names.update(_pycore.Node.__slots__)
    names = {
        name for name in names
        if name.startswith("_") and not name.startswith("__")
    }
    # The accessor, Branch and Scenario each keep the manager as ``_dag``;
    # the name says nothing about whose attribute is being read.
    names.discard("_dag")
    return names


def test_python_core_defines_private_names():
    """Guard for the test below: the set it checks against is not empty."""
    names = _core_private_names()
    assert {"_nodes", "_tweaks", "_stash", "_state", "_state_lock"} <= names


@pytest.mark.parametrize(
    "path", list(_outside_modules()), ids=lambda p: os.path.relpath(p, PACKAGE)
)
def test_module_uses_no_private_name_of_the_core(path):
    private = _core_private_names()
    with open(path) as source:
        tree = ast.parse(source.read(), filename=path)

    used = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or node.attr not in private:
            continue
        owner = node.value
        if isinstance(owner, ast.Name) and owner.id in ("self", "cls"):
            continue  # the module's own attribute of the same name
        used.append(f"line {node.lineno}: .{node.attr}")
    assert not used, (
        f"{os.path.relpath(path, REPO)} reaches into the core: {used}. "
        "Add what it needs to dag/_backend.py instead."
    )


def test_no_module_imports_the_python_core_directly():
    """Only dag/core.py chooses the core."""
    offenders = []
    for path in _outside_modules():
        if os.path.basename(path) == "core.py":
            continue
        with open(path) as source:
            tree = ast.parse(source.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("_pycore"):
                offenders.append(os.path.relpath(path, REPO))
            if isinstance(node, ast.ImportFrom) and any(
                alias.name == "_pycore" for alias in node.names
            ):
                offenders.append(os.path.relpath(path, REPO))
    assert not offenders


def test_public_names_are_unchanged():
    from dag import core

    for name in ("DagManager", "Node", "NodeKey", "NodeState", "Scenario", "scenario", "flush"):
        assert getattr(core, name) is getattr(_pycore, name)
    assert dag.Node is _pycore.Node
    assert dag.NodeKey is _backend.NodeKey
    assert dag.DagManager is _pycore.DagManager


def test_find_node_accepts_a_key_or_a_plain_tuple():
    dag.reset()

    class Model(dag.Model):
        @dag.computed
        def Value(self):
            return 1

    m = Model()
    manager = dag.DagManager.get_instance()
    assert manager.find_node((id(m), "Value", ())) is None
    m.Value()
    node = manager.find_node((id(m), "Value", ()))
    assert node is not None
    assert manager.find_node(dag.NodeKey(id(m), "Value", ())) is node
    dag.reset()
    assert manager.find_node((id(m), "Value", ())) is None


def test_read_only_views():
    dag.reset()

    class Model(dag.Model):
        @dag.computed(dag.Input | dag.Overridable)
        def X(self):
            return 1

        @dag.computed
        def Y(self):
            return self.X() + 1

    m = Model()
    manager = dag.DagManager.get_instance()
    assert manager.nodes() == []
    assert m.Y() == 2
    assert {node.method_name for node in manager.nodes()} == {"X", "Y"}
    manager.nodes().clear()  # a copy: the registry is untouched
    assert len(manager.nodes()) == 2

    assert manager.scenario_owner is None
    assert manager.overrides_in_effect() == []
    with dag.scenario():
        import threading
        assert manager.scenario_owner == threading.get_ident()
        m.X.override(5)
        with dag.scenario():
            m.X.override(7)
            (node, value), = manager.overrides_in_effect()
            assert node.method_name == "X" and value == 7
        (node, value), = manager.overrides_in_effect()
        assert value == 5
    assert manager.scenario_owner is None
    assert manager.overrides_in_effect() == []

    def callback(node):
        pass

    assert manager.watch_count() == 0
    m.Y.watch(callback)
    assert manager.watch_count() == 1
    assert manager.watch_count(m.Y._node.key) == 1
    assert manager.watch_count(m.X._node.key) == 0
    assert manager.pending_watch_count() == 0
    m.X.set(3)
    assert manager.pending_watch_count() == 1
    dag.flush()
    assert manager.pending_watch_count() == 0
    m.Y.unwatch(callback)
    assert manager.watch_count() == 0
    assert manager.waiting_threads() == set()


def test_core_backend_reports_the_python_core():
    assert dag.core_backend() == "python"


def _import_with(core):
    env = dict(os.environ, DAG_CORE=core, PYTHONPATH=REPO)
    return subprocess.run(
        [sys.executable, "-c", "import dag; print(dag.core_backend())"],
        env=env, capture_output=True, text=True,
    )


def test_dag_core_python_selects_the_python_core():
    for value in ("python", "PYTHON", " python ", ""):
        result = _import_with(value)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "python"


def test_dag_core_rust_fails_loudly_until_it_exists():
    result = _import_with("rust")
    assert result.returncode != 0
    assert "ImportError" in result.stderr
    assert "native core" in result.stderr


def test_unknown_dag_core_is_rejected():
    result = _import_with("cython")
    assert result.returncode != 0
    assert "ImportError" in result.stderr
    assert "'cython'" in result.stderr


def test_benchmark_harness_runs():
    result = subprocess.run(
        [sys.executable, os.path.join(REPO, "benchmarks", "core_benchmark.py"), "--quick"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "backend: python" in result.stdout
    assert "cached read obj.Cell()" in result.stdout
    assert "record 300 trades" in result.stdout
