"""
DAG - A dependency tracking and memoization framework for Python.

This framework provides:
- Automatic dependency tracking between functions
- Memoization with intelligent cache invalidation
- Support for scenarios via overrides and branches
- Parse-time dependency detection via AST analysis

Basic Usage:
    import dag

    class SimpleOption(dag.Model):
        @dag.computed
        def Pair(self):
            return 'EURUSD'

        @dag.computed(dag.Input)
        def Strike(self):
            return 1.0  # default value

        @dag.computed(dag.Overridable)
        def Spot(self):
            return 1.1

        @dag.computed
        def Payoff(self):
            return max(0, self.Spot() - self.Strike())

    # Create an option
    opt = SimpleOption()
    print(opt.Payoff())  # Computes and caches: 0.1

    # Change strike permanently
    opt.Strike = 1.05
    print(opt.Payoff())  # Recomputes: 0.05

    # Temporary override
    with dag.scenario():
        opt.Spot.override(1.2)
        print(opt.Payoff())  # Computes with overridden spot: 0.15
    # Spot reverts here
    print(opt.Payoff())  # Back to: 0.05

Key Concepts:
    - Model: Base class for objects with tracked methods
    - computed: Decorator to mark methods as computed functions
    - Input: Flag allowing permanent value changes
    - Overridable: Flag allowing temporary value overrides
    - scenario(): Context manager for temporary overrides
    - branch(): Creates parallel graph states

See the individual module documentation for more details.
"""

from .model import Model, Registry, RegistryMixin
from ._backend import CoreBackend
from .core import Scenario, DagManager, Node, NodeKey, core_backend, scenario, flush
from .decorators import ComputedFunctionAccessor, ComputedFunctionDescriptor, NodeChange, computed
from .exceptions import (
    ScenarioError,
    ConcurrentScenarioError,
    CycleError,
    DagError,
    DependencyError,
    EvaluationError,
    RecursionDepthError,
    UntrackedError,
    SetValueError,
    OverrideError,
)
from .flags import (
    NO_VALUE,
    CanChange,
    Input,
    Overridable,
    Flags,
    Serialized,
    Persisted,
    Optional,
)
from .parser import (
    Dependency,
    DependencyParseResult,
    DependencyPath,
    ParseStatus,
    parse_dependencies,
    parse_dependencies_detailed,
    parse_dependency_result,
)
from .state import Branch, Override, OverrideSet, apply_overrides, get_overrides, branch, untracked

__version__ = "0.1.0"

__all__ = [
    # Core classes
    "Model",
    "ComputedFunctionDescriptor",
    "ComputedFunctionAccessor",
    "Scenario",
    "DagManager",
    "core_backend",
    "Node",
    "NodeKey",
    "NodeChange",
    "Registry",
    "RegistryMixin",
    # Decorators
    "computed",
    # Flags
    "Flags",
    "Serialized",
    "Input",
    "Overridable",
    "Persisted",
    "Optional",
    "CanChange",
    "NO_VALUE",
    # State management
    "scenario",
    "branch",
    "Branch",
    "Override",
    "OverrideSet",
    "get_overrides",
    "apply_overrides",
    "untracked",
    "flush",
    # Parser
    "Dependency",
    "DependencyPath",
    "DependencyParseResult",
    "ParseStatus",
    "parse_dependencies",
    "parse_dependencies_detailed",
    "parse_dependency_result",
    # Exceptions
    "DagError",
    "DependencyError",
    "UntrackedError",
    "CycleError",
    "SetValueError",
    "OverrideError",
    "ScenarioError",
    "ConcurrentScenarioError",
    "EvaluationError",
    "RecursionDepthError",
]


def reset() -> None:
    """Reset the DAG manager (for testing)."""
    DagManager.reset()


# Convenience function for browsing the DAG
def browse(computed_accessor: ComputedFunctionAccessor) -> None:
    """
    Browse a computed function's dependencies and value.

    Similar to the graph browser described in the spec, this helps
    inspect how a calculation arrived at its result.
    """
    node = computed_accessor._node
    if node is None:
        print(f"Node not yet created for {computed_accessor._descriptor.name}")
        return

    print(f"Computed: {node.method_name}")
    print(f"State: {node.state.name}")
    print(f"Value: {node.value}")
    print(f"Flags: {node.flags}")
    print(f"Static deps: {node.static_deps}")
    print(f"Runtime inputs: {[k.method_name for k in node.inputs]}")
    print(f"Runtime outputs: {[k.method_name for k in node.outputs]}")


def filter_nodes(
    model_type: type,
    root_accessor: ComputedFunctionAccessor,
) -> list:
    """
    Find settable/overridable nodes in the graph under a root computed function.

    Walks the runtime dependency graph reachable from root_accessor's node
    and returns the nodes that belong to objects of the given type and can
    be changed (Input or Overridable). The runtime graph only exists after
    the root has been evaluated; an unevaluated root yields an empty list.

    Similar to dag.filter(sandra.cells.MarketInterface, p.Price) from the spec.
    """
    manager: CoreBackend = DagManager.get_instance()
    root = root_accessor._node
    if root is None:
        return []

    results = []
    seen = {root.key}
    stack = [root]
    while stack:
        node = stack.pop()
        obj = node.obj_ref()
        if (
            obj is not None
            and isinstance(obj, model_type)
            and node.flags & (Input | Overridable)
        ):
            results.append(node)
        for input_key in node.inputs:
            if input_key not in seen:
                seen.add(input_key)
                child = manager.get_node(input_key)
                if child is not None:
                    stack.append(child)

    return results


# Source registry for Pyodide compatibility
# In Pyodide, dynamically executed code doesn't have source attached.
# Applications can store source code here before exec() for the parser to find.
_source_registry: dict = {}


def get_model_nodes(model: Model) -> list:
    """
    Get all nodes associated with a model instance.

    Useful for visualization and debugging.

    Args:
        model: The Model instance to inspect

    Returns:
        A list of dicts with node information:
        - name: The method name
        - state: The node state (valid/invalid/evaluating/error)
        - value: String representation of the cached value
        - inputs: List of method names this node depends on
        - outputs: List of method names that depend on this node
    """
    nodes = []
    mgr: CoreBackend = DagManager.get_instance()
    for node in mgr.nodes():
        if node.key.obj_id == id(model):
            nodes.append({
                'name': node.method_name,
                'state': node.state.name.lower(),
                'value': repr(node.value) if node.value is not NO_VALUE else 'None',
                'inputs': [k.method_name for k in node.inputs],
                'outputs': [k.method_name for k in node.outputs],
            })
    return nodes
