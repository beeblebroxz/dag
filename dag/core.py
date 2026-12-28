"""
The DAG core in use.

The core is the part of dag that owns nodes, edges, evaluation, invalidation
and scenarios. This module chooses one implementation when dag is imported
and exports its classes under the names the rest of the package, and user
code, have always imported from here.

The choice is made from the ``DAG_CORE`` environment variable:

- unset or empty: the best core available
- ``python``: the pure-Python core (``dag._pycore``)
- ``rust``: the native core; ImportError if it is not installed

Only the Python core exists in this version. ``dag.core_backend()`` returns
the name of the core in use.
"""

from __future__ import annotations

import os

_REQUESTED = os.environ.get("DAG_CORE", "").strip().lower()

if _REQUESTED not in ("", "python", "rust"):
    raise ImportError(
        f"DAG_CORE={_REQUESTED!r} is not a core dag knows: "
        "use 'python' or 'rust', or leave it unset."
    )
if _REQUESTED == "rust":
    raise ImportError(
        "DAG_CORE=rust asks for the native core, which this version of dag "
        "does not include. Unset DAG_CORE or set it to 'python'."
    )

from ._pycore import (  # noqa: E402
    DagManager,
    Node,
    NodeKey,
    NodeState,
    Scenario,
    flush,
    scenario,
)

_BACKEND = "python"


def core_backend() -> str:
    """Name of the core in use: ``'python'`` or ``'rust'``."""
    return _BACKEND


__all__ = [
    "DagManager",
    "Node",
    "NodeKey",
    "NodeState",
    "Scenario",
    "core_backend",
    "flush",
    "scenario",
]
