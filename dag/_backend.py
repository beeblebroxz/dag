"""
The interface between the DAG core and the rest of the package.

The core owns nodes, edges, evaluation, invalidation, scenarios and the
thread guards. Everything else (decorators, models, branches and override
sets, diagnostics, UI bindings) reaches it only through what is declared
here, so that a core can be replaced without touching them:

- ``CoreBackend``: the manager, one per process.
- ``NodeView``: what may be read from a node.
- ``ScenarioCore``: what a scenario offers.

``NodeKey`` and ``NodeState`` are plain data shared by every core.

``tests/test_backend_seam.py`` checks that the modules outside the core use
no private name of it, and mypy checks that the Python core provides
everything declared here.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    FrozenSet,
    List,
    NamedTuple,
    Optional,
    Protocol,
    Set,
    Tuple,
)

if TYPE_CHECKING:
    from .model import Model


class NodeState(Enum):
    """State of a node in the DAG."""
    INVALID = auto()       # Value needs recalculation
    VALID = auto()         # Value is cached and valid
    EVALUATING = auto()    # Currently being evaluated (cycle detection)
    ERROR = auto()         # Evaluation resulted in an error


class NodeKey(NamedTuple):
    """
    Unique identifier for a node in the DAG.

    A node is identified by:
    - The object instance it belongs to
    - The method name
    - The arguments (for parameterized computed functions)

    A named tuple: immutable, hashable and usable as a dict key, with
    equality and hashing derived from (obj_id, method_name, args) at C speed.
    Every cached read builds and hashes one of these, so its cost matters.
    """
    obj_id: int              # id() of the Model instance
    method_name: str         # Name of the computed function
    args: Tuple[Any, ...]    # Hashable arguments


class NodeView(Protocol):
    """What the rest of the package, and watch callbacks, may read from a
    node. Nothing here changes the node."""

    @property
    def key(self) -> NodeKey: ...

    @property
    def method_name(self) -> str: ...

    @property
    def flags(self) -> int: ...

    @property
    def static_deps(self) -> Optional[FrozenSet[str]]: ...

    @property
    def obj_ref(self) -> Callable[[], Any]:
        """Call it for the node's model, or None once that is released."""
        ...

    @property
    def state(self) -> NodeState: ...

    @property
    def value(self) -> Any:
        """The cached result, or NO_VALUE when the node holds none."""
        ...

    @property
    def is_valid(self) -> bool: ...

    @property
    def has_set_value(self) -> bool: ...

    @property
    def inputs(self) -> Set[NodeKey]: ...

    @property
    def outputs(self) -> Set[NodeKey]: ...


class ScenarioCore(Protocol):
    """A scope for temporary overrides, entered with ``with``."""

    @property
    def layer_id(self) -> int: ...

    def __enter__(self) -> Any: ...

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any: ...

    def add_tweak(self, node: Any, new_value: Any) -> None:
        """Override node now; reverted when the scenario exits."""
        ...

    def defer_tweak(self, node: Any, new_value: Any) -> None:
        """Override node when the scenario is next entered."""
        ...


class CoreBackend(Protocol):
    """The manager of a core. ``Any`` stands for that core's own node and
    scenario types, which satisfy ``NodeView`` and ``ScenarioCore``."""

    # Nodes
    @property
    def find_node(self) -> Callable[[Any], Any]:
        """Look up an existing node by NodeKey, or by the plain
        ``(obj_id, method_name, args)`` tuple; None if there is none.
        This is the cached-read path: it must not take a lock."""
        ...

    def get_or_create_node(
        self,
        obj: Model,
        method_name: str,
        func: Callable,
        flags: int = ...,
        static_deps: Optional[FrozenSet[str]] = ...,
        args: Tuple[Any, ...] = ...,
    ) -> Any: ...

    def get_node(self, key: NodeKey) -> Any: ...

    def nodes(self) -> List[Any]:
        """A copy of every registered node."""
        ...

    # Values
    def evaluate(self, node: Any, args: Tuple[Any, ...] = ...) -> Any: ...

    def set_node_value(self, node: Any, value: Any) -> None: ...

    def clear_node_value(self, node: Any) -> None: ...

    def invalidate_node(self, node: Any, propagate_only: bool = ...) -> None: ...

    # Scenarios
    @property
    def current_context(self) -> Any:
        """The innermost scenario entered on this thread, or None."""
        ...

    @property
    def active_scenarios(self) -> Tuple[Any, ...]: ...

    def overrides_in_effect(self) -> List[Tuple[Any, Any]]:
        """(node, visible value) for every override active on this thread."""
        ...

    def next_layer_id(self) -> int: ...

    @property
    def scenario_owner(self) -> Optional[int]:
        """Id of the thread with a scenario or branch entered, if any."""
        ...

    def check_scenario_owner(self) -> None:
        """Raise ConcurrentScenarioError if another thread owns a scenario."""
        ...

    # Untracked calls
    def enter_untracked(self) -> Optional[NodeKey]: ...

    def exit_untracked(self, caller_key: Optional[NodeKey]) -> None: ...

    # Watches
    def subscribe(self, node_key: NodeKey, callback: Callable) -> None: ...

    def unsubscribe(self, node_key: NodeKey, callback: Callable) -> None: ...

    def flush(self) -> None: ...

    def watch_count(self, node_key: Optional[NodeKey] = ...) -> int:
        """Live watch callbacks on one node, or on all nodes."""
        ...

    def pending_watch_count(self) -> int:
        """Watched nodes with a notification waiting for flush()."""
        ...

    # Threads
    def waiting_threads(self) -> Set[int]:
        """Threads blocked on a node that another thread is evaluating."""
        ...


if TYPE_CHECKING:
    from . import _pycore

    def _python_core_provides_the_interface(
        manager: _pycore.DagManager,
        node: _pycore.Node,
        scenario: _pycore.Scenario,
    ) -> Tuple[CoreBackend, NodeView, ScenarioCore]:
        return manager, node, scenario
