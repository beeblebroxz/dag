"""Shared pytest configuration."""

import pytest

import dag


def pytest_collection_modifyitems(config, items):
    """Skip tests of the Python core's internals when another core is in use.

    A test marked ``python_core`` drives private state of ``dag._pycore``
    (its locks, a node's state, the walks in progress) to force a situation
    that cannot be reached through the public API alone. The behaviour each
    one protects is listed in
    docs/superpowers/plans/2026-12-28-rust-core.md.
    """
    if dag.core_backend() == "python":
        return
    skip = pytest.mark.skip(reason="drives internals of the Python core")
    for item in items:
        if "python_core" in item.keywords:
            item.add_marker(skip)
