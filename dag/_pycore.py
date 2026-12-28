"""
Core DAG infrastructure: Node class, DAG manager, and evaluation engine.

The DAG tracks dependencies between computed functions and manages:
- Caching of computed values
- Invalidation propagation when values change
- Bottom-up evaluation of the dependency graph
- Branch and scenario management for overrides

This is the pure-Python core. ``dag.core`` chooses the core in use and the
rest of the package reaches it only through the interface in
``dag._backend``; nothing outside this module may use its private names.
"""

from __future__ import annotations

import inspect
import logging
import sys
import threading
import weakref
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Literal,
    NamedTuple,
    Optional,
    Set,
    Tuple,
)

from ._backend import NodeKey, NodeState
from .exceptions import (
    ConcurrentScenarioError,
    CycleError,
    EvaluationError,
    OverrideError,
    RecursionDepthError,
    UntrackedError,
)
from .flags import NO_VALUE, Flags

if TYPE_CHECKING:
    from .model import Model


logger = logging.getLogger(__name__)

__all__ = [
    "DagManager",
    "Node",
    "NodeKey",
    "NodeState",
    "Scenario",
    "flush",
    "scenario",
]


# The states by name. An attribute lookup on an Enum class runs Python code
# on some versions, which is too slow for the read path and is not allowed
# at all under _flip_lock (see below).
_INVALID = NodeState.INVALID
_VALID = NodeState.VALID
_EVALUATING = NodeState.EVALUATING
_ERROR = NodeState.ERROR


# One lock and condition for the state of every node, rather than one per
# node: a ``threading.Condition`` costs several hundred bytes, and a node
# only needs one while two threads want the same node at the same moment.
# The lock is held for a state transition only, never while a computed
# function runs. Threads waiting for another thread's evaluation all wait on
# the one condition and re-check their own node when woken.
_state_lock = threading.RLock()
_state_changed = threading.Condition(_state_lock)

# Guards every write of a node's ``_state``, and nothing else. Invalidation
# must not wait for _state_lock (see ``Node.invalidate``), so when that is
# busy it flips the state without it. Doing that with no lock at all would
# be a check followed by a write, and the write could land on top of an
# EVALUATING another thread had published in between: the node would look
# INVALID while its evaluation was still running, a later invalidation
# would stop at it instead of passing through to its dependents, and they
# would keep a result computed from a value that had since changed.
# Nothing but the read and write of ``_state`` happens while this is held:
# no other lock, no call into Python code, no allocation, nothing that can
# run a garbage collection callback (which could invalidate a node and come
# back for this lock on the same thread). So it can always be waited for.
_flip_lock = threading.Lock()


class Node:
    """
    A node in the dependency graph representing a computed function invocation.

    Nodes store:
    - The cached value
    - Input edges (nodes this depends on)
    - Output edges (nodes that depend on this)
    - State (valid/invalid/evaluating)
    - Flags from the decorator

    Uses ``__slots__`` and creates its edge sets on first use, because a
    large model has one node per cell per object and most of them have few
    edges or none.
    """

    __slots__ = (
        "key",
        "obj_ref",                # Weak reference to the Model
        "method_name",
        "func",                   # The original computed function
        "flags",
        # Static dependencies detected at parse time (None = source
        # unparseable, so dependencies are unknown and the untracked check
        # is skipped).
        "static_deps",
        # Cached value and state
        "_value",
        "_state",
        "_error",
        # Set value (if applicable)
        "_set_value",
        # Runtime edges, None until the first edge is added. Read them
        # through ``inputs`` / ``outputs`` unless avoiding the allocation.
        "_inputs",
        "_outputs",
        "_evaluating_thread_id",
        # Bumped whenever an invalidation reaches this node from a thread
        # other than its evaluator. An evaluation compares the count before
        # and after to detect that an input changed underneath it (see
        # DagManager._settle).
        "_invalidation_count",
        "__weakref__",
    )

    def __init__(
        self,
        key: NodeKey,
        obj_ref: weakref.ref,
        method_name: str,
        func: Callable,
        flags: int = Flags.NONE,
        static_deps: Optional[FrozenSet[str]] = frozenset(),
    ) -> None:
        self.key = key
        self.obj_ref = obj_ref
        self.method_name = method_name
        self.func = func
        self.flags = flags
        self.static_deps = static_deps
        self._value: Any = NO_VALUE
        self._state = _INVALID
        self._error: Optional[Exception] = None
        self._set_value: Any = NO_VALUE
        self._inputs: Optional[Set[NodeKey]] = None
        self._outputs: Optional[Set[NodeKey]] = None
        self._evaluating_thread_id: Optional[int] = None
        self._invalidation_count = 0

    def __repr__(self) -> str:
        return (
            f"Node({self.method_name!r}, args={self.key.args!r}, "
            f"state={self._state.name})"
        )

    @property
    def inputs(self) -> Set[NodeKey]:
        """Runtime input edges (keys of the nodes this one depends on)."""
        edges = self._inputs
        if edges is None:
            edges = self._inputs = set()
        return edges

    @inputs.setter
    def inputs(self, edges: Set[NodeKey]) -> None:
        self._inputs = edges

    @property
    def outputs(self) -> Set[NodeKey]:
        """Runtime output edges (keys of the nodes that depend on this one)."""
        edges = self._outputs
        if edges is None:
            edges = self._outputs = set()
        return edges

    @outputs.setter
    def outputs(self, edges: Set[NodeKey]) -> None:
        self._outputs = edges

    @property
    def value(self) -> Any:
        return self._value

    @property
    def state(self) -> NodeState:
        return self._state

    @property
    def is_valid(self) -> bool:
        return self._state is _VALID

    @property
    def has_set_value(self) -> bool:
        return self._set_value is not NO_VALUE

    @property
    def has_result(self) -> bool:
        """Whether the last evaluation finished, with a value or an error.

        Dependents may have consumed either outcome (a dependent can catch a
        dependency's exception and cache a fallback), so invalidation must
        treat an ERROR node like a VALID one.
        """
        state = self._state
        return state is _VALID or state is _ERROR

    def invalidate(self) -> None:
        """Mark this node as needing recalculation, discarding a cached
        value or a cached error.

        May be called from any thread, with or without the state lock.
        The state and the value must change together: if they were written
        one after the other with no lock, another thread could re-evaluate
        the node in between and be left VALID with its value wiped. So the
        change is made under the state lock when that is free. The lock is
        never waited for, because invalidation can run from a garbage
        collection callback while this thread holds other locks. If it is
        busy, only the state is flipped (one write, nothing to tear) and the
        stale value stays until the next evaluation replaces it.

        The state itself is only ever written under ``_flip_lock``, so the
        flip cannot overwrite a state another thread set after the check.
        """
        if not _state_lock.acquire(blocking=False):
            with _flip_lock:
                state = self._state
                if state is _VALID or state is _ERROR:
                    self._state = _INVALID
            return
        try:
            with _flip_lock:
                state = self._state
                if state is _VALID or state is _ERROR:
                    self._state = _INVALID
                else:
                    return
            self._value = NO_VALUE
            self._error = None
        finally:
            _state_lock.release()

    def set_valid(self, value: Any) -> None:
        """Mark this node as valid with the given value.

        The value is written before the state, so that a reader which sees
        VALID without taking the lock finds a value already in place.
        """
        self._value = value
        with _flip_lock:
            self._state = _VALID
        self._error = None

    def set_error(self, error: Exception) -> None:
        """Mark this node as having an error."""
        self._error = error
        with _flip_lock:
            self._state = _ERROR
        self._value = NO_VALUE

    def get_effective_value(self) -> Tuple[bool, Any]:
        """
        Get the effective value considering permanent set values.

        Returns (has_override, value) where has_override indicates if
        the value came from an explicit set rather than computation.
        """
        if self._set_value is not NO_VALUE:
            return (True, self._set_value)
        return (False, self._value)


class _Stash(NamedTuple):
    """What a node held before a scenario discarded it (see
    ``DagManager._walk_invalidation``), so the scenario can put it back."""
    node: Node
    state: NodeState                 # VALID or ERROR
    value: Any
    error: Optional[Exception]
    inputs: FrozenSet[NodeKey]       # the node's input edges at the time
    # What each input showed before the scenario, flattened: key, then
    # three fields compared by identity (see ``DagManager._input_seen``).
    # The result is put back only if every input shows exactly that again.
    # A computed function is a function of what it reads, so the result is
    # then right however the inputs came to hold those values, and the node
    # goes back above inputs that hold results and will forward changes.
    seen: Tuple[Any, ...]
    # The enclosing scenarios that held nothing for the node at the time.
    # If the node is evaluated before this result is put back, they are
    # told it was computed under their overrides; putting this result back
    # makes that untrue again, and the mark is removed.
    untouched_by: Tuple["Scenario", ...]


# Stash markers for a node whose earlier result cannot be put back.
# _COMPUTED_IN_SCENARIO: the node was evaluated while the scenario's
# overrides were in effect, so what it holds is not a value from before the
# scenario and must not be stashed as one.
# _NOT_KEPT: the scenario discarded the node's result without being able to
# keep it. Nothing that consumed that result can be put back either.
_COMPUTED_IN_SCENARIO: Any = None
_NOT_KEPT: Any = False
_MISSING: Any = object()
# First field of an input's entry in ``_Stash.seen`` when what it showed was
# an override or a set value rather than a computed result (whose first
# field is its state).
_SEEN_OVERRIDE: Any = object()
_SEEN_SET: Any = object()


@dataclass
class _ExecutionState:
    """Per-thread DAG execution state."""

    eval_stack: List[NodeKey] = field(default_factory=list)
    evaluating_node: Optional[Node] = None
    context_stack: List["Scenario"] = field(default_factory=list)
    dependency_stack: List[Set[NodeKey]] = field(default_factory=list)
    tweaks: Dict[NodeKey, Any] = field(default_factory=dict)
    untracked_callers: Dict[NodeKey, int] = field(default_factory=dict)


class DagManager:
    """
    Singleton manager for the DAG.

    Handles:
    - Node registry
    - Evaluation scenario stack
    - Dependency tracking during evaluation
    - Invalidation propagation
    """

    _instance: Optional[DagManager] = None
    _lock = threading.Lock()

    # Lookup of an existing node by key, or by the plain tuple that equals
    # it: the registry's own ``dict.get``, bound once, because every cached
    # read goes through it. Takes no lock.
    find_node: Callable[[Any], Optional[Node]]

    def __new__(cls) -> DagManager:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._init()
        return cls._instance

    def _init(self) -> None:
        """Initialize the DAG manager."""
        self._nodes: Dict[NodeKey, Node] = {}
        self.find_node = self._nodes.get
        # Per-object index, so releasing an object touches only its own
        # nodes: obj id -> keys of its nodes, and obj id -> the one weak
        # reference (shared by all of the object's nodes) whose callback
        # cleans them up. Both are guarded by _nodes_lock.
        self._object_nodes: Dict[int, Set[NodeKey]] = {}
        self._object_refs: Dict[int, weakref.ref] = {}
        self._nodes_lock = threading.RLock()
        self._thread_state = threading.local()
        self._layer_counter: int = 0
        self._layer_lock = threading.Lock()
        self._subscriptions: Dict[NodeKey, List[weakref.ref]] = {}
        self._subscriptions_lock = threading.RLock()
        self._pending_notifications: Set[NodeKey] = set()
        self._scenario_owner: Optional[int] = None
        self._scenario_depth: int = 0
        self._scenario_lock = threading.Lock()
        # Wait-for graph for cross-thread deadlock detection:
        # thread id -> key of the node that thread is blocked waiting on.
        self._threads_waiting: Dict[int, NodeKey] = {}
        self._waiting_lock = threading.Lock()
        # Scenarios that are entered, outermost first, each holding the
        # results it discarded (``Scenario._stash``) so they can be put back
        # when it exits. Scenarios are owned by one thread at a time, so
        # this is one stack; but invalidation can arrive from any thread (a
        # set() already under way, an object released elsewhere), so every
        # per-node step that reads or writes a stash is made under
        # _stash_lock. That lock is a leaf: nothing is waited for while it
        # is held.
        self._stash_layers: List[Scenario] = []
        self._stash_lock = threading.RLock()
        # One entry per invalidation walk in progress, on any thread. Two
        # things rely on a walk being visible to the others while it runs:
        # - A walk normally stops at an INVALID node, whose dependents were
        #   invalidated when it became INVALID. That is not yet true of a
        #   node another walk has just reset on its way down, so while any
        #   other walk is in progress a walk continues through INVALID
        #   nodes (see _mark_stale).
        # - A walk adds itself before looking at _stash_layers, and a
        #   scenario looks here before stashing. So a walk that started
        #   before the scenario existed, and therefore does not know to
        #   drop stashed results, is always seen.
        self._walks: List[None] = []
        # Threads blocked in evaluate() waiting for another thread's result.
        # Guarded by the state lock; lets _settle skip the notify when, as
        # is almost always the case, nobody is waiting.
        self._state_waiters: int = 0

    @classmethod
    def get_instance(cls) -> DagManager:
        """Get the singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the DAG manager (mainly for testing)."""
        with cls._lock:
            if cls._instance is not None:
                cls._instance._init()

    def _get_execution_state(self) -> _ExecutionState:
        """Get the execution state for the current thread."""
        state = getattr(self._thread_state, "state", None)
        if state is None:
            state = _ExecutionState()
            self._thread_state.state = state
        return state

    def get_tweak_value(self, node_key: NodeKey) -> Any:
        """Get the active scenario override for a node in the current thread."""
        return self._get_execution_state().tweaks.get(node_key, NO_VALUE)

    def set_tweak_value(self, node_key: NodeKey, value: Any) -> None:
        """Set or clear the active scenario override for a node in the current thread."""
        state = self._get_execution_state()
        if value is NO_VALUE:
            state.tweaks.pop(node_key, None)
        else:
            state.tweaks[node_key] = value

    def _get_effective_value(self, node: Node) -> Tuple[bool, Any]:
        """Resolve the value visible to the current thread."""
        tweak_value = self.get_tweak_value(node.key)
        if tweak_value is not NO_VALUE:
            return (True, tweak_value)
        return node.get_effective_value()

    def enter_untracked(self) -> Optional[NodeKey]:
        """Disable dependency tracking for the current caller scope."""
        state = self._get_execution_state()
        caller = state.evaluating_node
        if caller is None:
            return None

        state.untracked_callers[caller.key] = state.untracked_callers.get(caller.key, 0) + 1
        return caller.key

    def exit_untracked(self, caller_key: Optional[NodeKey]) -> None:
        """Restore dependency tracking for a caller scope."""
        if caller_key is None:
            return

        state = self._get_execution_state()
        depth = state.untracked_callers.get(caller_key, 0)
        if depth <= 1:
            state.untracked_callers.pop(caller_key, None)
        else:
            state.untracked_callers[caller_key] = depth - 1

    def _is_untracked_for(self, caller_key: NodeKey) -> bool:
        """Return whether dependency tracking is disabled for the given caller."""
        return self._get_execution_state().untracked_callers.get(caller_key, 0) > 0

    def _record_dependency(self, from_node: Node, to_node: Node) -> None:
        """Record a runtime dependency for the currently evaluating node."""
        state = self._get_execution_state()
        if not state.dependency_stack or state.evaluating_node is None:
            return

        if state.evaluating_node.key != from_node.key:
            return

        state.dependency_stack[-1].add(to_node.key)

        # Install the output edge now, before the caller reads to_node's
        # value, rather than when the caller finishes. A change to to_node
        # made by another thread while the caller is still evaluating then
        # finds the caller and marks its result stale.
        outputs = to_node._outputs
        if outputs is None or from_node.key not in outputs:
            with self._nodes_lock:
                to_node.outputs.add(from_node.key)

    def _finalize_dependencies(self, node: Node, new_inputs: Set[NodeKey]) -> None:
        """Make a node's input edges exactly those its evaluation discovered.

        The edges from the previous evaluation stay in place while the node
        recomputes, so an invalidation arriving mid-evaluation still reaches
        it; only here, once the new inputs are known, are the edges to inputs
        it no longer reads removed.

        ``new_inputs`` is taken over by the node and may be added to.
        """
        if self._stash_layers:
            # While a scenario may still put this node's earlier result
            # back, keep the edges that result depends on, so a change to
            # one of those inputs still reaches the node and cancels that.
            for layer in self._stash_layers:
                entry = layer._stash.get(node.key)
                if entry:
                    new_inputs.update(entry.inputs)
        old_inputs = node._inputs
        if not old_inputs and not new_inputs:
            return
        with self._nodes_lock:
            node._inputs = new_inputs or None
            if old_inputs:
                for input_key in old_inputs - new_inputs:
                    input_node = self._nodes.get(input_key)
                    if input_node is not None and input_node._outputs:
                        input_node._outputs.discard(node.key)
            for input_key in new_inputs:
                input_node = self._nodes.get(input_key)
                if input_node is not None:
                    input_node.outputs.add(node.key)

    def _settle(self, node: Node, started_at: int) -> None:
        """Finish an evaluation whose outcome was just stored on the node.

        If an invalidation from another thread reached the node while it was
        evaluating, the outcome was computed from an input that has since
        changed: it is discarded and the node left INVALID, so the next read
        recomputes. Storing the outcome first and checking the count second
        pairs with ``_mark_stale``, which bumps the count first and reads the
        state second, so one of the two always sees the other.

        Caller must hold the state lock.
        """
        if node._invalidation_count != started_at:
            node.invalidate()
        node._evaluating_thread_id = None
        if self._state_waiters:
            _state_changed.notify_all()

    def _validate_dependency(self, from_node: Node, to_node: Node) -> None:
        """Ensure a runtime dependency was declared statically.

        Best-effort safety net, called only for same-object calls (cross-object
        calls cannot be resolved by the AST parser; see ``evaluate``). It is
        intentionally **name-based**: it confirms the callee's method name is
        among the names the parser detected being called on ``self``. A missing
        name raises so the author can declare the dependency; a coincidental
        match (e.g. a name seen only inside a ``self.x().Method()`` chain) is
        accepted. That looseness is safe: ``_record_dependency`` records the
        runtime edge regardless, so invalidation stays correct even when this
        check lets a call through. Tightening it to only direct ``self.X()``
        calls would risk false positives on chains whose receiver returns
        ``self``, for no correctness gain.
        """
        # None means the parser could not read from_node's source, so its
        # dependencies are unknown: track the call at runtime without rejecting.
        if from_node.static_deps is None:
            return
        if to_node.method_name in from_node.static_deps:
            return

        raise UntrackedError(
            f"Undeclared dependency from '{from_node.method_name}' to '{to_node.method_name}'. "
            "Wrap the call in dag.untracked(...) if this is intentional."
        )

    def _cleanup_object_nodes(
        self,
        obj_id: int,
        dead_ref: Optional[weakref.ref] = None,
    ) -> None:
        """Remove nodes for an object that has been garbage-collected.

        ``dead_ref`` is the weak reference whose callback triggered the
        cleanup. If it is no longer the one registered for ``obj_id`` (the
        manager was reset, or the id now belongs to another object), the
        call is stale and does nothing.
        """
        dead: Dict[NodeKey, Node] = {}
        stale_outputs: List[Node] = []
        thread_id = threading.get_ident()
        exec_state = self._get_execution_state()
        # Dependents this thread is evaluating, with the dead nodes each one
        # read. Only possible when the object died inside an evaluation.
        orphaned: Dict[NodeKey, Tuple[Node, List[Node]]] = {}

        with self._nodes_lock:
            if dead_ref is not None and self._object_refs.get(obj_id) is not dead_ref:
                return
            self._object_refs.pop(obj_id, None)
            # Unregister every node first, so the lookups below find only
            # surviving nodes and the dead nodes' own edges stay intact.
            for key in self._object_nodes.pop(obj_id, ()):
                node = self._nodes.pop(key, None)
                if node is not None:
                    dead[key] = node

            for node in dead.values():
                for input_key in node._inputs or ():
                    input_node = self._nodes.get(input_key)
                    if input_node is not None and input_node._outputs:
                        input_node._outputs.discard(node.key)

                for output_key in node._outputs or ():
                    output_node = self._nodes.get(output_key)
                    if output_node is None:
                        continue
                    if output_node._inputs:
                        output_node._inputs.discard(node.key)
                    stale_outputs.append(output_node)
                    if exec_state.eval_stack and self._is_evaluating_here(output_node, thread_id):
                        orphaned.setdefault(output_key, (output_node, []))[1].append(node)

            # A temporary model created and released inside an evaluation:
            # the evaluating node keeps its result, so it takes over what the
            # dead nodes depended on, or it would never hear of a change.
            for target, consumed in orphaned.values():
                donors: Dict[NodeKey, Node] = {}
                pending = list(consumed)
                while pending:
                    node = pending.pop()
                    if node.key in donors:
                        continue
                    donors[node.key] = node
                    pending.extend(
                        dead[input_key]
                        for input_key in node._inputs or ()
                        if input_key in dead
                    )
                self._adopt_inputs(target, donors.values(), exec_state)

        with self._subscriptions_lock:
            for key in dead:
                self._subscriptions.pop(key, None)

        if self._stash_layers:
            with self._stash_lock:
                for layer in self._stash_layers:
                    for key in dead:
                        layer._stash.pop(key, None)

        for output_node in stale_outputs:
            self.invalidate_node(output_node)

    def get_or_create_node(
        self,
        obj: Model,
        method_name: str,
        func: Callable,
        flags: int = Flags.NONE,
        static_deps: Optional[FrozenSet[str]] = frozenset(),
        args: Tuple[Any, ...] = (),
    ) -> Node:
        """Get an existing node or create a new one."""
        key = NodeKey(id(obj), method_name, args)
        # Lock-free for the common case of a node that already exists. An
        # object's nodes are removed when it dies, before its id can be
        # reused, so a hit always belongs to obj.
        node = self._nodes.get(key)
        if node is not None:
            return node
        with self._nodes_lock:
            node = self._nodes.get(key)
            if node is None:
                node = Node(
                    key=key,
                    obj_ref=self._object_ref(obj),
                    method_name=method_name,
                    func=func,
                    flags=flags,
                    static_deps=static_deps,
                )
                self._nodes[key] = node
                object_keys = self._object_nodes.get(key.obj_id)
                if object_keys is None:
                    object_keys = self._object_nodes[key.obj_id] = set()
                object_keys.add(key)

            return node

    def _object_ref(self, obj: Model) -> weakref.ref:
        """Return the weak reference shared by all of obj's nodes, creating
        it (with the cleanup callback) on first use.

        One reference per object means one callback when the object dies,
        rather than one per node. Caller must hold ``_nodes_lock``.
        """
        obj_id = id(obj)
        obj_ref = self._object_refs.get(obj_id)
        if obj_ref is None or obj_ref() is not obj:
            manager_ref = weakref.ref(self)

            def _on_object_gc(dead_ref: weakref.ref) -> None:
                manager = manager_ref()
                if manager is not None:
                    manager._cleanup_object_nodes(obj_id, dead_ref)

            obj_ref = weakref.ref(obj, _on_object_gc)
            self._object_refs[obj_id] = obj_ref
        return obj_ref

    def get_node(self, key: NodeKey) -> Optional[Node]:
        """Get a node by its key.

        Takes no lock: a single dict lookup is atomic, and callers include
        invalidation walks that must never wait.
        """
        return self._nodes.get(key)

    # Read-only views, for diagnostics and tests. Each returns a copy.
    def nodes(self) -> List[Node]:
        """Every node currently registered."""
        with self._nodes_lock:
            return list(self._nodes.values())

    @property
    def scenario_owner(self) -> Optional[int]:
        """Id of the thread that has a scenario or branch entered, if any."""
        return self._scenario_owner

    def waiting_threads(self) -> Set[int]:
        """Ids of the threads blocked on a node another thread is evaluating."""
        with self._waiting_lock:
            return set(self._threads_waiting)

    def watch_count(self, node_key: Optional[NodeKey] = None) -> int:
        """Number of live watch callbacks on one node, or on all of them."""
        with self._subscriptions_lock:
            if node_key is not None:
                refs_lists = [self._subscriptions.get(node_key, [])]
            else:
                refs_lists = list(self._subscriptions.values())
            return sum(1 for refs in refs_lists for ref in refs if ref() is not None)

    def pending_watch_count(self) -> int:
        """Number of watched nodes with a notification waiting for flush()."""
        with self._subscriptions_lock:
            return len(self._pending_notifications)

    def overrides_in_effect(self) -> List[Tuple[Node, Any]]:
        """Each node overridden by the current thread's active scenarios,
        once, with the value now visible for it. Outermost scenario first."""
        unique_nodes = {
            node.key: node
            for ctx in self.active_scenarios
            for node, _old_value in ctx._tweaks
        }
        return [
            (node, self.get_tweak_value(node.key))
            for node in unique_nodes.values()
        ]

    def evaluate(self, node: Node, args: Tuple[Any, ...] = ()) -> Any:
        """
        Evaluate a node, computing its value if necessary.

        Uses bottom-up evaluation: dependencies are evaluated first.
        Results are cached for valid nodes.

        Runtime dependencies are tracked: when node A calls node B during
        evaluation, B is recorded as a dependency of A.
        """
        owner = self._scenario_owner
        if owner is not None and owner != threading.get_ident():
            raise ConcurrentScenarioError(owner, threading.get_ident())
        try:
            state: _ExecutionState = self._thread_state.state
        except AttributeError:
            state = self._get_execution_state()

        # Track runtime dependency: if we're evaluating another node,
        # this node becomes a dependency of that node
        caller = state.evaluating_node
        if caller is not None and caller is not node and caller.key != node.key:
            if not (state.untracked_callers and self._is_untracked_for(caller.key)):
                # The parser only detects calls rooted at `self`, so the
                # static-dependency check can only apply to same-object calls.
                # Cross-object calls (e.g. iterating a collection of other
                # models) are impossible to resolve statically; track them at
                # runtime so invalidation still propagates, but don't reject them.
                if caller.key.obj_id == node.key.obj_id:
                    self._validate_dependency(caller, node)
                self._record_dependency(caller, node)

        # Fast path, no lock: an override, a set value or a cached result.
        # Each is a single read except the cached result, where the state is
        # read before the value. Writers store the value before publishing
        # VALID, so the value read here is one the node held while valid, or
        # NO_VALUE if an invalidation cleared it in between, in which case
        # (as for an Optional node that cached NO_VALUE) the locked path
        # below decides.
        if state.tweaks:
            value = state.tweaks.get(node.key, NO_VALUE)
            if value is not NO_VALUE:
                return value
        value = node._set_value
        if value is not NO_VALUE:
            return value
        if node._state is _VALID:
            value = node._value
            if value is not NO_VALUE:
                return value

        current_thread_id = threading.get_ident()
        cycle_error: Optional[CycleError] = None
        started_at = 0

        with _state_lock:
            # Re-checked on every iteration: after waking from wait() the node
            # may have become valid/overridden, failed into ERROR, or revealed a
            # cycle, so all conditions are re-evaluated from the top.
            while True:
                has_override, override_value = self._get_effective_value(node)
                if has_override:
                    return override_value
                if node.is_valid:
                    return node.value

                if node.key in state.eval_stack:
                    cycle_path = state.eval_stack[state.eval_stack.index(node.key):]
                    cycle_str = " -> ".join(k.method_name for k in cycle_path)
                    cycle_error = CycleError(
                        f"Cyclic dependency detected: {cycle_str} -> {node.key.method_name}"
                    )
                    break

                # Another thread is computing this node: release the lock and
                # wait, then loop back to re-check the conditions above.
                if (
                    node.state == _EVALUATING
                    and node._evaluating_thread_id != current_thread_id
                ):
                    # Registering the wait detects wait-for cycles (thread A
                    # waiting on a node evaluated by thread B that is waiting
                    # on a node evaluated by A) and raises CycleError instead
                    # of deadlocking.
                    self._register_wait(current_thread_id, node)
                    self._state_waiters += 1
                    try:
                        _state_changed.wait()
                    finally:
                        self._state_waiters -= 1
                        self._unregister_wait(current_thread_id)
                    continue

                node._evaluating_thread_id = current_thread_id
                with _flip_lock:
                    node._state = _EVALUATING
                # Read after the state is published: an invalidation that
                # arrives from here on is seen by _settle.
                started_at = node._invalidation_count
                break

        if cycle_error is not None:
            raise cycle_error

        state.eval_stack.append(node.key)
        state.dependency_stack.append(set())
        previous_evaluating = state.evaluating_node
        state.evaluating_node = node

        try:
            # Get the object
            obj = node.obj_ref()
            if obj is None:
                raise EvaluationError(node.method_name, RuntimeError("Object has been garbage collected"))

            # Evaluate the function
            # Dependencies will be tracked as computed functions are called
            result = node.func(obj, *args)

            # Cache the result
            with _state_lock:
                node.set_valid(result)
                self._settle(node, started_at)
            return result

        except Exception as e:
            if isinstance(e, RecursionError):
                # The chain of dependencies is deeper than the interpreter's
                # stack allows. Report that once, by name, rather than as a
                # RecursionError wrapped again at every level on the way up.
                depth_error = RecursionDepthError(
                    node.method_name, e, sys.getrecursionlimit()
                )
                depth_error.__cause__ = e
                e = depth_error

            with _state_lock:
                # Optional covers failed calculations. An undeclared
                # dependency or a cycle is a mistake in the model, here or in
                # anything this node called, and has to surface.
                if node.flags & Flags.Optional and not self._is_model_error(e):
                    node.set_valid(NO_VALUE)
                    self._settle(node, started_at)
                    return NO_VALUE

                node.set_error(e)
                self._settle(node, started_at)

            if isinstance(e, (UntrackedError, RecursionDepthError)):
                raise e

            raise EvaluationError(node.method_name, e) from e

        finally:
            # Unwind this thread's bookkeeping first, with no Python-level
            # calls, so it stays consistent even when the stack is exhausted.
            discovered_inputs = state.dependency_stack.pop()
            state.eval_stack.pop()
            state.evaluating_node = previous_evaluating
            if (
                node._state is _EVALUATING
                and node._evaluating_thread_id == current_thread_id
            ):
                # The handler above could not finish (a second RecursionError
                # while recording the first, or a BaseException such as
                # KeyboardInterrupt). Never leave the node EVALUATING: other
                # threads would wait for it for ever.
                with _flip_lock:
                    node._state = _INVALID
                node._evaluating_thread_id = None
                with _state_lock:
                    if self._state_waiters:
                        _state_changed.notify_all()
            if self._stash_layers:
                # A result computed under a scenario's overrides is not a
                # value from before that scenario. Mark it so a later
                # override in the same scenario does not stash it as one.
                for layer in self._stash_layers:
                    if layer._tweaks:
                        layer._stash.setdefault(node.key, _COMPUTED_IN_SCENARIO)
            self._finalize_dependencies(node, discovered_inputs)

    @staticmethod
    def _is_model_error(error: BaseException) -> bool:
        """Whether error reports a mistake in the model rather than a failed
        calculation: an UntrackedError, a CycleError or a chain too deep
        for the interpreter's stack, however many EvaluationErrors it was
        wrapped in on the way up."""
        while isinstance(error, EvaluationError) and not isinstance(error, RecursionDepthError):
            error = error.original_error
        return isinstance(error, (UntrackedError, CycleError, RecursionDepthError))

    def invalidate_node(self, node: Node, propagate_only: bool = False) -> None:
        """
        Invalidate a node and propagate to dependents.

        When a node is invalidated, all nodes that depend on it must also be
        invalidated. Traversal is iterative (an explicit stack) so that very
        deep dependency chains do not exceed Python's recursion limit.

        Args:
            node: The node to invalidate
            propagate_only: If True, only propagate to dependents without
                           invalidating this node (used when set changes)
        """
        if propagate_only:
            self._queue_subscription(node.key)
            self._walk_invalidation(node, reset_root=False, always_propagate=True)
        else:
            self._walk_invalidation(node, reset_root=True, always_propagate=False)

    def _walk_invalidation(
        self,
        root: Node,
        *,
        reset_root: bool,
        always_propagate: bool,
        scenario: Optional[Scenario] = None,
        stash: bool = False,
    ) -> None:
        """Walk the dependents of root, invalidating them.

        Args:
            root: Where the change happened.
            reset_root: Invalidate root itself, if it holds a result.
            always_propagate: Visit root's dependents even when root was not
                reset. Needed when root's visible value changed without its
                state changing (a set value or an override served from an
                INVALID node).
            scenario: The entered scenario this walk applies or reverts an
                override for. None for any other change (a "base" walk).
            stash: With ``scenario``: keep each result the walk discards in
                the scenario, to be put back when it exits.

        A walk started from inside an evaluation on this thread (an on-graph
        scenario applying or reverting an override) can invalidate nodes
        that an evaluating node has already consumed. That node will finish
        VALID above INVALID inputs, and an INVALID node stops later walks, so
        the evaluating node would never hear about changes further up. To
        prevent that, the walk records which nodes it reset on the way to
        each evaluating node, and the evaluating node inherits their inputs
        as direct dependencies (see ``_inherit_inputs``).

        Stashed results (see ``_mark_stale_in_scenario``): an override
        changes what its dependents evaluate to only until the scenario
        exits, so the results they held are kept and restored by
        ``_leave_stash_layer``. A base walk means the state underneath the
        scenarios changed, so it drops the stash of every node it visits,
        and visits the dependents of a node that had one even if the node
        itself is INVALID.
        """
        # Announce the walk before looking for scenarios; see _init. The
        # list is held locally in case the manager is reset meanwhile.
        walks = self._walks
        walks.append(None)
        try:
            level = -1
            stash_into = None
            if scenario is not None:
                try:
                    level = self._stash_layers.index(scenario)
                    stash_into = scenario if stash else None
                except ValueError:
                    # Not entered (overrides applied to a scenario object
                    # directly): there is no exit to put results back at,
                    # and what the thread sees changes for good, as far as
                    # any entered scenario knows. A base walk.
                    pass
            self._walk(root, reset_root, always_propagate, level, stash_into)
        finally:
            walks.pop()

    def _walk(
        self,
        root: Node,
        reset_root: bool,
        always_propagate: bool,
        level: int,
        stash_into: Optional[Scenario],
    ) -> None:
        """The traversal behind ``_walk_invalidation``.

        ``level`` is the position in ``_stash_layers`` of the scenario the
        walk belongs to, or -1 for a base walk. ``stash_into`` is that
        scenario when discarded results are to be kept.
        """
        thread_id = threading.get_ident()
        exec_state = self._get_execution_state()
        # Whether any scenario may be holding results. Read once: a base
        # walk that finds none here is seen by any scenario entered later
        # through _walks, and that scenario stashes nothing meanwhile.
        in_scenario = bool(self._stash_layers)
        # Only then can the walk reach a node this thread is evaluating.
        tracking = bool(exec_state.eval_stack)
        # Nodes passed through without a change of state: ones another
        # thread is evaluating, and INVALID ones while another walk is in
        # progress. Unlike invalidated nodes they need an explicit visited
        # set to keep a cyclic edge from looping the walk forever.
        in_flight: Set[NodeKey] = set()
        # Used only when tracking: nodes this walk reset, the walk's edges
        # in reverse (child -> parents), and the evaluating nodes it reached.
        reset: Dict[NodeKey, Node] = {}
        parents: Dict[NodeKey, List[NodeKey]] = {}
        reached: Dict[NodeKey, Node] = {}
        stack: List[NodeKey] = []

        def mark(node: Node) -> bool:
            if in_scenario:
                return self._mark_stale_in_scenario(
                    node, thread_id, in_flight, level, stash_into
                )
            return self._mark_stale(node, thread_id, in_flight)

        def visit_dependents(node: Node, was_reset: bool) -> None:
            outputs = list(node._outputs) if node._outputs else []
            if tracking and was_reset:
                reset[node.key] = node
                for output_key in outputs:
                    parents.setdefault(output_key, []).append(node.key)
            stack.extend(outputs)

        root_reset = (
            reset_root
            and not self._is_evaluating_here(root, thread_id)
            and mark(root)
        )
        if not (root_reset or always_propagate):
            return
        visit_dependents(root, root_reset)

        while stack:
            output_node = self._nodes.get(stack.pop())
            if output_node is None:
                continue
            if tracking and self._is_evaluating_here(output_node, thread_id):
                reached[output_node.key] = output_node
                continue
            if mark(output_node):
                visit_dependents(output_node, True)

        for target in reached.values():
            self._inherit_inputs(target, reset, parents, exec_state)

    @staticmethod
    def _is_evaluating_here(node: Node, thread_id: int) -> bool:
        """Whether node is being evaluated by the given (current) thread."""
        return (
            node._state is _EVALUATING
            and node._evaluating_thread_id == thread_id
        )

    def _inherit_inputs(
        self,
        target: Node,
        reset: Dict[NodeKey, Node],
        parents: Dict[NodeKey, List[NodeKey]],
        exec_state: _ExecutionState,
    ) -> None:
        """Make target, a node this thread is evaluating, depend directly on
        the inputs of every node a walk reset on its way to target.

        Those nodes are what target consumed and has now lost: they are
        INVALID, so they will not forward later invalidations, and when they
        are next evaluated (outside the scenario, possibly along a different
        code path) their own input edges may change. Their inputs as of now
        are exactly what target's result depends on.
        """
        # Reset nodes from which the walk reached target.
        upstream: Dict[NodeKey, Node] = {}
        pending = list(parents.get(target.key, ()))
        while pending:
            key = pending.pop()
            node = reset.get(key)
            if node is None or key in upstream:
                continue
            upstream[key] = node
            pending.extend(parents.get(key, ()))

        # Inputs that were themselves reset are adopted too: a settable or
        # overridable one can still change directly, and that walk starts
        # from its own dependents.
        self._adopt_inputs(target, upstream.values(), exec_state)

    def _adopt_inputs(
        self,
        target: Node,
        donors: Iterable[Node],
        exec_state: _ExecutionState,
    ) -> None:
        """Add the inputs of donors to the dependencies of target, a node
        this thread is evaluating, installing the edges immediately."""
        try:
            depth = exec_state.eval_stack.index(target.key)
        except ValueError:
            return
        discovered = exec_state.dependency_stack[depth]

        with self._nodes_lock:
            for node in donors:
                for input_key in node._inputs or ():
                    input_node = self._nodes.get(input_key)
                    if input_node is None or input_key == target.key:
                        continue
                    discovered.add(input_key)
                    input_node.outputs.add(target.key)

    def _mark_stale(self, node: Node, thread_id: int, in_flight: Set[NodeKey]) -> bool:
        """Apply an invalidation to one node; return whether its dependents
        must be visited too.

        - INVALID: nothing to do. Its dependents were invalidated when it
          became INVALID, unless another walk is in progress and may be the
          one that reset it (see ``_pass_through_invalid``).
        - VALID or ERROR: reset to INVALID. ERROR is included because a
          dependent that caught the error is VALID with a fallback and must
          recompute once the error may clear.
        - EVALUATING on this thread: the change comes from inside the node's
          own evaluation (an on-graph scenario, or the release of a temporary
          model), and the evaluation already accounts for it. Left alone.
        - EVALUATING on another thread: that evaluation may have read the
          old input. The count is bumped so ``_settle`` discards its result,
          and the walk continues: the callers waiting for this result up
          that thread's stack are EVALUATING dependents and get the same
          treatment.

        Never waits for a lock. Correctness against a concurrent
        ``_settle`` relies on ordering: the count is bumped before the state
        is read.
        """
        if self._is_evaluating_here(node, thread_id):
            return False

        node._invalidation_count += 1
        state = node._state
        if state is _INVALID:
            return self._pass_through_invalid(node.key, in_flight)
        if state is _EVALUATING:
            if node.key in in_flight:
                return False
            in_flight.add(node.key)
        else:
            node.invalidate()
        self._queue_subscription(node.key)
        return True

    def _pass_through_invalid(self, key: NodeKey, in_flight: Set[NodeKey]) -> bool:
        """Whether a walk must visit the dependents of an INVALID node.

        Normally not. But a walk resets a node before it reaches the node's
        dependents, so while another walk is in progress an INVALID node may
        sit above results that walk has yet to discard. Stopping here would
        let this walk's caller go on to read one of them, and miss its own
        change. So the walk continues, once per node.
        """
        if len(self._walks) > 1 and key not in in_flight:
            in_flight.add(key)
            return True
        return False

    def _mark_stale_in_scenario(
        self,
        node: Node,
        thread_id: int,
        in_flight: Set[NodeKey],
        level: int,
        stash_into: Optional[Scenario],
    ) -> bool:
        """``_mark_stale`` for a walk made while scenarios are entered.

        On top of what ``_mark_stale`` does:

        - The stash of this node in every scenario inside the walk's own
          (every scenario, for a base walk) is dropped: what those hold is a
          result from a state that has now changed. A node that had one
          counts as changed even if it is INVALID, so the walk goes on to
          the dependents whose stashed results consumed it.
        - With ``stash_into``, a result the walk discards is kept in that
          scenario, unless the scenario already holds an earlier one for the
          node (the first is the one from before the scenario).

        Everything from reading the node's state to storing the stash is
        one step under ``_stash_lock``, so that a base walk on another
        thread either resets the node before this reads it, or drops the
        stash after this stores it. Nothing in that step allocates an
        object the garbage collector tracks, because a collection can
        release a model and run a base walk right here, on this thread.
        """
        if self._is_evaluating_here(node, thread_id):
            return False

        node._invalidation_count += 1
        key = node.key
        layers = self._stash_layers

        # Built before the lock is taken, and checked against the node
        # again inside it.
        entry: Optional[_Stash] = None
        if stash_into is not None and key not in stash_into._stash and node.has_result:
            entry = self._make_stash(node, stash_into)

        changed = passed = False
        with self._stash_lock:
            index = len(layers) - 1
            while index > level:
                if layers[index]._stash.pop(key, _MISSING) is not _MISSING:
                    changed = True
                index -= 1

            state = node._state
            if state is _VALID or state is _ERROR:
                if stash_into is not None:
                    held = stash_into._stash.get(key, _MISSING)
                    if held is _MISSING:
                        kept = (
                            entry is not None
                            # Another walk may be about to discard this
                            # result for a change this scenario did not make.
                            and len(self._walks) == 1
                            # Not waited for. If it is busy, another thread
                            # may be about to discard the result it has just
                            # stored.
                            and _state_lock.acquire(blocking=False)
                        )
                        if kept:
                            assert entry is not None
                            try:
                                kept = (
                                    node._state is entry.state
                                    and node._value is entry.value
                                    and node._error is entry.error
                                )
                            finally:
                                _state_lock.release()
                        stash_into._stash[key] = entry if kept else _NOT_KEPT
                    elif held is _COMPUTED_IN_SCENARIO:
                        # Computed under the scenario and now discarded by
                        # it. Recorded as such, so that nothing which read
                        # that result is put back above this node.
                        stash_into._stash[key] = _NOT_KEPT
                node.invalidate()
                changed = True
            elif state is _EVALUATING:
                if key not in in_flight:
                    in_flight.add(key)
                    if stash_into is not None and not stash_into._stash.get(key):
                        stash_into._stash[key] = _NOT_KEPT
                    changed = True
            else:
                passed = self._pass_through_invalid(key, in_flight)

        if changed:
            self._queue_subscription(key)
        return changed or passed

    def _make_stash(self, node: Node, scenario: Scenario) -> Optional[_Stash]:
        """Capture what node holds now, for scenario to put back later.

        Returns None if the result cannot be put back, because what one of
        its inputs showed before the scenario is no longer known.
        """
        inputs = frozenset(node._inputs) if node._inputs else frozenset()
        stash = scenario._stash
        tweaks = self._get_execution_state().tweaks
        seen: List[Any] = []
        for input_key in inputs:
            input_node = self._nodes.get(input_key)
            if input_node is None:
                return None
            # An override first, as in evaluation. One made by this
            # scenario hides what was there before it, which is what the
            # node read: an enclosing scenario's override, or nothing.
            tweak = tweaks.get(input_key, NO_VALUE)
            if tweak is not NO_VALUE:
                for tweaked, previous in scenario._tweaks:
                    if tweaked.key == input_key:
                        tweak = previous
                        break
            if tweak is not NO_VALUE:
                seen += (input_key, _SEEN_OVERRIDE, tweak, None)
                continue
            set_value = input_node._set_value
            if set_value is not NO_VALUE:
                seen += (input_key, _SEEN_SET, set_value, None)
                continue
            held = stash.get(input_key, _MISSING)
            if held is _MISSING:
                # Untouched by this scenario: it shows now what it showed
                # before.
                state = input_node._state
                if state is not _VALID and state is not _ERROR:
                    return None
                seen += (input_key, state, input_node._value, input_node._error)
            elif held:
                # Discarded by this scenario, which kept what it held.
                seen += (input_key, held.state, held.value, held.error)
            else:
                # Computed under this scenario, or discarded and not kept.
                return None
        key = node.key
        untouched_by = []
        for layer in self._stash_layers:
            if layer is scenario:
                break
            if key not in layer._stash:
                untouched_by.append(layer)
        return _Stash(
            node, node._state, node._value, node._error, inputs,
            tuple(seen), tuple(untouched_by),
        )

    def _stash_override_target(self, node: Node, scenario: Scenario) -> None:
        """Keep the cached result of a node that scenario is about to
        override.

        The override hides the node's own result without discarding it, but
        reverting the override does discard it (see ``Scenario.__exit__``).
        Stashing it here lets the exit put it back like any other.
        """
        key = node.key
        if scenario not in self._stash_layers or key in scenario._stash:
            return
        if not node.has_result:
            return
        entry = self._make_stash(node, scenario)
        if entry is None:
            return
        with self._stash_lock:
            if self._walks or key in scenario._stash:
                return
            if not _state_lock.acquire(blocking=False):
                return
            try:
                if (
                    node._state is entry.state
                    and node._value is entry.value
                    and node._error is entry.error
                ):
                    scenario._stash[key] = entry
            finally:
                _state_lock.release()

    def _enter_stash_layer(self, scenario: Scenario) -> None:
        """Start keeping the results that scenario's overrides discard."""
        with self._stash_lock:
            if scenario not in self._stash_layers:
                self._stash_layers.append(scenario)

    def _leave_stash_layer(self, scenario: Scenario, restore: bool, remove: bool) -> None:
        """Put back the results scenario stashed, now that its overrides
        are reverted, and (with ``remove``) stop tracking it.

        A result is put back only if all of these hold:

        - No base walk dropped it: nothing it depends on changed underneath
          the scenario.
        - The node is INVALID, which is how reverting the overrides leaves
          everything computed under them.
        - Every input shows exactly what it showed when the result was
          computed (``_inputs_show_the_same``). Inputs are therefore put
          back first. This is what makes the result right; the first
          condition only spares the comparison.
        - ``restore`` is set and scenario is the innermost one entered.
          Scenarios exited out of order put nothing back.
        """
        restored: List[_Stash] = []
        with self._stash_lock:
            layers = self._stash_layers
            stash = scenario._stash
            if restore and layers and layers[-1] is scenario:
                for key in list(stash):
                    self._restore_stashed(key, stash, restored)
            stash.clear()
            if remove and scenario in layers:
                layers.remove(scenario)

        if not restored:
            return
        # The node ran with extra input edges while the scenario could still
        # put its result back (see _finalize_dependencies). Its edges are
        # again those of the result it holds.
        with self._nodes_lock:
            for entry in restored:
                node = entry.node
                if node._state is not entry.state or node._value is not entry.value:
                    continue
                current = node._inputs or set()
                if current == entry.inputs:
                    continue
                for input_key in current - entry.inputs:
                    input_node = self._nodes.get(input_key)
                    if input_node is not None and input_node._outputs:
                        input_node._outputs.discard(node.key)
                node._inputs = set(entry.inputs) or None
                for input_key in entry.inputs:
                    input_node = self._nodes.get(input_key)
                    if input_node is not None:
                        input_node.outputs.add(node.key)

    def _restore_stashed(
        self,
        key: NodeKey,
        stash: Dict[NodeKey, Any],
        restored: List[_Stash],
    ) -> None:
        """Put back the result stashed for key, after those of the inputs
        it requires. Caller must hold ``_stash_lock``.

        Iterative: the chain of stashed inputs can be as deep as the graph.
        An entry is removed from ``stash`` when it is settled either way, so
        each is looked at once.
        """
        pending = [key]
        queued = {key}
        while pending:
            current = pending[-1]
            entry = stash.get(current)
            if not entry:
                pending.pop()
                continue
            # Inputs that still wait to be put back themselves go first.
            waiting = [
                input_key for input_key in entry.inputs
                if input_key not in queued and stash.get(input_key)
            ]
            if waiting:
                pending.extend(waiting)
                queued.update(waiting)
                continue
            pending.pop()
            # Re-read: collecting `waiting` allocates, and a collection can
            # run a base walk that drops this entry.
            if stash.pop(current, None) is not entry:
                continue
            node: Node = entry.node
            if self._nodes.get(current) is not node:
                continue
            if not self._inputs_show_the_same(entry):
                continue
            if node._state is not _INVALID:
                continue
            if not _state_lock.acquire(blocking=False):
                continue
            try:
                if node._state is _INVALID:
                    node._value = entry.value
                    node._error = entry.error
                    state = entry.state
                    with _flip_lock:
                        node._state = state
                    restored.append(entry)
                    # The node holds what it held before this scenario, so
                    # an enclosing scenario that had nothing for it then has
                    # nothing to remember now. Left marked as computed under
                    # that scenario, the node could not be stashed by it
                    # later, and would then drop the edges that a result
                    # stashed further up still depends on.
                    for layer in entry.untouched_by:
                        if layer._stash.get(current, _MISSING) is _COMPUTED_IN_SCENARIO:
                            del layer._stash[current]
            finally:
                _state_lock.release()

    def _inputs_show_the_same(self, entry: _Stash) -> bool:
        """Whether every input of a stashed result shows what it showed
        when the result was computed: the same override, the same set
        value, or the very same cached result.

        Compared by identity, so a recomputed input counts as different
        even if its new value is equal. That only costs a recomputation.
        """
        seen = entry.seen
        tweaks = self._get_execution_state().tweaks
        index = 0
        count = len(seen)
        while index < count:
            input_node = self._nodes.get(seen[index])
            if input_node is None:
                return False
            kind = seen[index + 1]
            value = seen[index + 2]
            tweak = tweaks.get(seen[index], NO_VALUE)
            if tweak is not NO_VALUE:
                if kind is not _SEEN_OVERRIDE or value is not tweak:
                    return False
            elif input_node._set_value is not NO_VALUE:
                if kind is not _SEEN_SET or value is not input_node._set_value:
                    return False
            elif (
                kind is _SEEN_OVERRIDE
                or kind is _SEEN_SET
                or input_node._state is not kind
                or input_node._value is not value
                or input_node._error is not seen[index + 3]
            ):
                return False
            index += 4
        return True

    def invalidate_dependents(
        self,
        node: Node,
        reset: bool = False,
        scenario: Optional[Scenario] = None,
        stash: bool = False,
    ) -> None:
        """
        Invalidate the dependents of a node, whatever the node's own state.

        Used when a node's visible value changes through a set value or an
        override: the node may be INVALID (it serves the set value without
        being evaluated), so its state says nothing about its dependents.

        Args:
            node: The node whose value changed.
            reset: Also discard the node's own cached result, for a change
                that reverts it to its computed value.
            scenario: The entered scenario whose override is being applied
                or reverted, if that is what changed the value.
            stash: With ``scenario``: keep the discarded results in it, to
                be put back when it exits.
        """
        self._walk_invalidation(
            node,
            reset_root=reset,
            always_propagate=True,
            scenario=scenario,
            stash=stash,
        )

    def set_node_value(self, node: Node, value: Any) -> None:
        """Permanently set a node's value, invalidating dependents and
        notifying the node's own watchers.

        Single choke point for every permanent-write path (``accessor.set``
        and ``NodeChange.apply``), so their invalidation and notification
        semantics cannot drift apart.
        """
        self.check_scenario_owner()
        node._set_value = value
        # Nothing to walk for a node nobody has read. The value is written
        # before the edges are looked at, and a reader installs its edge
        # before reading the value, so one of the two always sees the other.
        if node._outputs:
            self.invalidate_dependents(node)
        self._queue_subscription(node.key)

    def clear_node_value(self, node: Node) -> None:
        """Clear a node's permanent set value, reverting it to its computed
        value.

        Dependents are invalidated explicitly rather than via
        ``invalidate_node``: a node that was set before ever being evaluated
        is still INVALID (``evaluate`` serves the set value without validating
        the node), so ``invalidate_node``'s already-invalid short-circuit
        would skip dependents that consumed the set value.
        """
        self.check_scenario_owner()
        node._set_value = NO_VALUE
        self.invalidate_dependents(node, reset=True)
        self._queue_subscription(node.key)

    def add_dependency(self, from_node: Node, to_node: Node) -> None:
        """Add a dependency edge: from_node depends on to_node."""
        from_node.inputs.add(to_node.key)
        to_node.outputs.add(from_node.key)

    def remove_dependency(self, from_node: Node, to_node: Node) -> None:
        """Remove a dependency edge."""
        from_node.inputs.discard(to_node.key)
        to_node.outputs.discard(from_node.key)

    def _claim_scenario_ownership(self) -> None:
        """Claim scenario/branch ownership for the current thread (fail-fast on conflict)."""
        tid = threading.get_ident()
        with self._scenario_lock:
            if self._scenario_owner is None:
                self._scenario_owner = tid
                self._scenario_depth = 1
            elif self._scenario_owner == tid:
                self._scenario_depth += 1
            else:
                raise ConcurrentScenarioError(self._scenario_owner, tid)

    def _release_scenario_ownership(self) -> None:
        """Release one level of scenario/branch ownership for the current thread."""
        with self._scenario_lock:
            if self._scenario_owner != threading.get_ident():
                return  # only the owning thread may release; ignore foreign/no-op calls
            if self._scenario_depth > 0:
                self._scenario_depth -= 1
                if self._scenario_depth == 0:
                    self._scenario_owner = None

    def _register_wait(self, thread_id: int, node: Node) -> None:
        """Record that thread_id is about to block waiting for node.

        Walks the wait-for chain (node's evaluator -> the node that thread
        waits on -> its evaluator -> ...) under one lock; check and
        registration are atomic, so for any two threads about to deadlock,
        whichever registers second sees the other and raises CycleError.
        """
        with self._waiting_lock:
            evaluator = node._evaluating_thread_id
            while evaluator is not None:
                if evaluator == thread_id:
                    raise CycleError(
                        f"Cross-thread cyclic dependency detected while "
                        f"waiting for '{node.method_name}': the threads "
                        "evaluating these nodes are waiting on each other."
                    )
                waited_key = self._threads_waiting.get(evaluator)
                if waited_key is None:
                    break
                waited_node = self.get_node(waited_key)
                evaluator = (
                    waited_node._evaluating_thread_id
                    if waited_node is not None
                    else None
                )
            self._threads_waiting[thread_id] = node.key

    def _unregister_wait(self, thread_id: int) -> None:
        """Remove thread_id from the wait-for graph after it wakes."""
        with self._waiting_lock:
            self._threads_waiting.pop(thread_id, None)

    def check_scenario_owner(self) -> None:
        """Reject DAG access from a thread other than the active scenario owner."""
        owner = self._scenario_owner  # lock-free single-attribute read (GIL-atomic)
        if owner is not None and owner != threading.get_ident():
            raise ConcurrentScenarioError(owner, threading.get_ident())

    # Scenario management
    def push_context(self, ctx: Scenario) -> None:
        """Push a new scenario onto the stack."""
        state = self._get_execution_state()
        state.context_stack.append(ctx)

    def pop_context(self) -> Optional[Scenario]:
        """Pop the current scenario from the stack."""
        state = self._get_execution_state()
        if state.context_stack:
            ctx = state.context_stack.pop()
            return ctx
        return None

    @property
    def current_context(self) -> Optional[Scenario]:
        """Get the current scenario."""
        state = self._get_execution_state()
        if state.context_stack:
            return state.context_stack[-1]
        return None

    @property
    def active_scenarios(self) -> Tuple[Scenario, ...]:
        """The current thread's active scenarios, outermost first."""
        return tuple(self._get_execution_state().context_stack)

    def next_layer_id(self) -> int:
        """Get the next branch ID."""
        with self._layer_lock:
            self._layer_counter += 1
            return self._layer_counter

    # Subscriptions
    def subscribe(self, node_key: NodeKey, callback: Callable) -> None:
        """Subscribe to notifications when a node is invalidated.

        Callbacks are weakly held: a callback dies with its owner. Bound
        methods are held via ``weakref.WeakMethod`` (a plain ``weakref.ref``
        would die immediately, since each ``obj.method`` access creates a
        transient bound-method object).
        """
        ref: weakref.ref
        if inspect.ismethod(callback):
            ref = weakref.WeakMethod(callback)
        else:
            ref = weakref.ref(callback)
        with self._subscriptions_lock:
            if node_key not in self._subscriptions:
                self._subscriptions[node_key] = []
            self._subscriptions[node_key].append(ref)

    def unsubscribe(self, node_key: NodeKey, callback: Callable) -> None:
        """Remove a previously subscribed callback (matched by equality, so a
        fresh bound-method object identifies its registration)."""
        with self._subscriptions_lock:
            refs = self._subscriptions.get(node_key)
            if not refs:
                return
            kept = [
                ref for ref in refs
                if ref() is not None and ref() != callback
            ]
            if kept:
                self._subscriptions[node_key] = kept
            else:
                self._subscriptions.pop(node_key, None)
                self._pending_notifications.discard(node_key)

    def _queue_subscription(self, node_key: NodeKey) -> None:
        """Enqueue a pending notification for a watched node (dispatched on flush)."""
        # Checked first without the lock: almost no node is watched.
        if node_key not in self._subscriptions:
            return
        with self._subscriptions_lock:
            if node_key in self._subscriptions:
                self._pending_notifications.add(node_key)

    def flush(self) -> None:
        """Dispatch pending notifications (one per watched node that changed
        since the last flush) and clear the pending set."""
        with self._subscriptions_lock:
            pending = list(self._pending_notifications)
            self._pending_notifications.clear()

        for node_key in pending:
            node = self.get_node(node_key)
            if node is None:
                continue

            with self._subscriptions_lock:
                callbacks = list(self._subscriptions.get(node_key, []))

            for cb_ref in callbacks:
                cb = cb_ref()
                if cb is None:
                    continue
                # An earlier callback in this dispatch may have unwatched it.
                with self._subscriptions_lock:
                    if cb_ref not in self._subscriptions.get(node_key, ()):
                        continue
                try:
                    cb(node)
                except Exception:
                    # Watch callbacks must not interrupt the DAG, but their
                    # failures must be visible rather than silently dropped.
                    logger.exception(
                        "Watch callback for %r failed", node.method_name
                    )

            # Drop dead references from the list as it stands now. Writing
            # back the snapshot taken before dispatch would undo any watch or
            # unwatch a callback (or another thread) made in the meantime.
            with self._subscriptions_lock:
                current = self._subscriptions.get(node_key)
                if current is not None:
                    alive = [ref for ref in current if ref() is not None]
                    if alive:
                        self._subscriptions[node_key] = alive
                    else:
                        del self._subscriptions[node_key]


class Scenario:
    """
    A scenario for temporary overrides.

    Overrides made within a scenario are automatically reverted when
    the scenario exits.
    """

    def __init__(self):
        self._dag = DagManager.get_instance()
        self._tweaks: List[Tuple[Node, Any]] = []  # (node, old_override_value)
        # Hard references to every overridden object, keyed by id. Overrides
        # are stored under NodeKey, which carries id(obj): if the object died
        # mid-scenario, a new object allocated at the same address would
        # inherit its overrides. Released when the scenario exits.
        self._held_objects: Dict[int, Any] = {}
        self._layer_id = self._dag.next_layer_id()
        # Results this scenario's overrides discarded, to be put back when
        # it exits: a _Stash, or one of the markers defined next to it.
        # Managed by DagManager (see _walk_invalidation).
        self._stash: Dict[NodeKey, Any] = {}
        # How many times the scenario is currently entered.
        self._entered = 0
        # Overrides to apply on the next entry (see defer_tweak).
        self._deferred: List[Tuple[Node, Any]] = []

    def __enter__(self) -> Scenario:
        self._dag._claim_scenario_ownership()
        self._dag.push_context(self)
        self._dag._enter_stash_layer(self)
        self._entered += 1
        if self._deferred:
            deferred, self._deferred = self._deferred, []
            try:
                for node, value in deferred:
                    self.add_tweak(node, value)
            except BaseException:
                self.__exit__(None, None, None)
                raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> Literal[False]:
        reverted = False
        try:
            # Revert all overrides
            for node, old_value in reversed(self._tweaks):
                self._dag.set_tweak_value(node.key, old_value)
                # Always invalidate dependents when reverting an override:
                # they need to recompute with the original value. When the
                # node reverts to its computed value, its own cached result
                # is discarded too, as part of the same walk, so that a node
                # evaluating on this thread inherits its inputs.
                self._dag.invalidate_dependents(
                    node, reset=old_value is NO_VALUE, scenario=self
                )
                # The reverted node changed too: notify its own watchers.
                self._dag._queue_subscription(node.key)
            reverted = True
        finally:
            # The overrides are gone, so the objects no longer need pinning
            # and a later re-entry must not revert them a second time.
            self._tweaks.clear()
            self._entered = max(self._entered - 1, 0)
            # Everything computed under the overrides is now INVALID. Put
            # back what the same nodes held before the scenario, where
            # nothing underneath has changed since.
            self._dag._leave_stash_layer(
                self, restore=reverted, remove=self._entered == 0
            )
            self._held_objects.clear()
            self._dag.pop_context()
            self._dag._release_scenario_ownership()
        return False

    def add_tweak(self, node: Node, new_value: Any) -> None:
        """Record an override for later reversion."""
        self._dag.check_scenario_owner()
        obj = node.obj_ref()
        if obj is None:
            raise OverrideError(
                node.method_name,
                f"Cannot override '{node.method_name}': its object has been "
                "garbage collected",
            )
        self._held_objects[node.key.obj_id] = obj
        old_value = self._dag.get_tweak_value(node.key)
        self._dag._stash_override_target(node, self)
        self._tweaks.append((node, old_value))
        self._dag.set_tweak_value(node.key, new_value)
        # Must invalidate dependents even if this node is already invalid
        # (e.g., when node has a set_value but state is INVALID). What they
        # held is kept, to be put back when the scenario exits.
        self._dag.invalidate_dependents(node, scenario=self, stash=True)
        # The overridden node itself changed: notify its own watchers,
        # mirroring how set() notifies the node it sets.
        self._dag._queue_subscription(node.key)

    def defer_tweak(self, node: Node, new_value: Any) -> None:
        """Record an override to be applied when the scenario is entered.

        Used for a scenario that is built before its ``with`` block
        (``dag.apply_overrides``). Applying on entry keeps the override
        inside the block, like every other override, and lets the scenario
        put back what it discards. The object is held from now on, so the
        node cannot be released in between.
        """
        obj = node.obj_ref()
        if obj is None:
            raise OverrideError(
                node.method_name,
                f"Cannot override '{node.method_name}': its object has been "
                "garbage collected",
            )
        self._held_objects[node.key.obj_id] = obj
        self._deferred.append((node, new_value))

    @property
    def layer_id(self) -> int:
        return self._layer_id


# Convenience function for creating scenarios
def scenario() -> Scenario:
    """Create a new DAG scenario for temporary overrides."""
    return Scenario()


# Module-level function for flushing subscriptions
def flush() -> None:
    """Dispatch all pending subscription notifications."""
    DagManager.get_instance().flush()
