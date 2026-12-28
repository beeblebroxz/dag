# DAG Framework - Project Context for Claude

## Overview

This is a DAG (Directed Acyclic Graph) based dependency tracking and memoization framework for Python. It's inspired by functional reactive programming patterns used in quantitative finance for pricing derivatives and managing complex calculation graphs.

## Project Structure

```
dag/
├── __init__.py          # Public API exports
├── core.py              # Chooses the core (DAG_CORE) and re-exports its classes
├── _backend.py          # Interface between the core and everything else; NodeKey, NodeState
├── _pycore.py           # The pure-Python core: DagManager, Node, Scenario
├── decorators.py        # @computed decorator, ComputedFunctionDescriptor
├── model.py             # Model base class, Registry pattern
├── flags.py             # Input, Overridable, Optional, etc.
├── state.py             # Branches, Overrides, OverrideSets, untracked mode
├── parser.py            # AST-based dependency parsing
├── exceptions.py        # Custom exception hierarchy
└── ui/                  # UI binding framework
    ├── __init__.py
    ├── app.py           # DagApp for Tkinter
    ├── bindings.py      # OutputBinding, InputBinding, TwoWayBinding
    └── widgets.py       # BoundLabel, BoundEntry, etc.

examples/
├── calculator.py        # Simple Tkinter calculator
├── option_pricer.py     # Black-Scholes pricer (Tkinter)
└── option_pricer_web.py # Black-Scholes pricer (Web UI)

tests/
├── test_basic.py        # Core functionality tests
├── test_cycles.py       # Cycle detection tests
├── test_watch.py        # Watch/notification tests
├── test_ui_bindings.py  # UI framework tests
└── ...                  # Additional test files
```

## Testing

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_basic.py
```

Tests marked `python_core` drive private state of `dag/_pycore.py` and are
skipped on any other core. `tests/test_backend_seam.py` fails if a module
outside the core uses one of its private names.

## Core and Backends

The core (nodes, edges, evaluation, invalidation, scenarios, thread guards)
is being given a second, native implementation; see
`docs/superpowers/specs/2026-12-28-rust-core-design.md` and the plan next to
it. Only the Python core exists so far.

- `dag/core.py` picks the core at import from `DAG_CORE` (`python`, `rust`,
  or unset for the best available); `dag.core_backend()` names it.
- Everything outside the core holds the manager as a `CoreBackend`
  (`dag/_backend.py`) and may use only what that declares. mypy enforces it.
  To give another module something new from the core, add it to
  `CoreBackend`, `NodeView` or `ScenarioCore` and implement it in the core.
- `DagManager.find_node` is the registry's bound `dict.get`: the cached-read
  path, so it stays a plain attribute and takes no lock.
- Benchmarks: `python benchmarks/core_benchmark.py` (about 15 s; `--json`
  to save). Recorded runs are in `benchmarks/results/`, each with its
  environment. Compare only runs from the same machine and Python.

## Coding Conventions

- Type hints are used throughout
- Docstrings follow Google style
- Tests use pytest with fixtures
- Each module has a clear single responsibility
- **Computed functions use PascalCase** (e.g., `Spot`, `Strike`, `Price`, `TimeToExpiry`)
  - This distinguishes them from regular Python methods which use `snake_case`
  - Similar to how spreadsheet cells or financial model nodes are named
  - Examples: `def Spot(self)`, `def RiskFreeRate(self)`, `def Delta(self)`

---

## Original Design Specification

*The following is derived from the original DAG framework specification document.*

### Motivation and Philosophy

**Core Principles:**
- Object-oriented, lazy, memoization framework
- Dependency tracking and memoization - cache expensive computations or I/O operations
- Track inputs via parse-time constructs
- Lazy evaluation - compute only when needed
- Repeatable computations/Pure functions - stateless functions like Excel formulas
- Scenarios - captured as deltas or absolute overrides to nodes

**Architectural Goals:**
- **Model/View abstraction** - DAG models the dataflow/interaction between objects; UIs watch nodes
- **Distributed computing** - State is externalized from the computation
- **Abstraction** - Implementation is delegated (e.g., pricers use market models)
- **Database integration** - Objects can be persisted and loaded on demand

### Models

Models are the fundamental building blocks:
- Plain old Python objects that inherit from `dag.Model`
- Implicitly associated with a registry for persistence
- **Lazy and externalized state** with these consequences:
  - No constructor arguments allowed - use default calculated values
  - No member variables - use `Input` functions instead
  - Everything is a function - use `set`/`override` to mutate state
- Standard procedural member functions are supported alongside computed functions
- `@dag.computed` decorator defines a computed function
- Mutually dependent values can be handled via `inverse` functions
- Persistence was a design goal: `Persisted` (== `Input | Serialized`) marks values for serialization, but no persistence layer is currently implemented (`Serialized` is a declarative marker; the `Input` bit is what makes `Persisted` cells settable)
- Watches notify when recalculations are required (but cannot intercept them)

### Computed Functions

**Evaluation Model:**
- The DAG parser transforms the syntax tree at parse time to detect dependencies
- The DAG caches valid invocations
- Stepping through a DAG function is **bottom up** rather than top down
- A computed function can be set or overridden to replace its computed value

**Purity Requirements - Computed functions must be pure:**
- Cannot change other computed functions during a calculation
- Never depend upon global variables or external state
- Must be repeatable - same inputs always produce same outputs

**Control Flow:**
Given computed functions where `C = self.A() + self.B()`, `A = self.B() + 1`, and `B = 2 + 3`:
- Calling `self.C()` executes in order: B → A → C

**Exception Handling:**
- Bottom-up control flow means you cannot catch exceptions from dependencies
- Lazy memoization means we cannot raise an exception when a dependency fails (we'd have to remember every possible invocation chain)
- Use `Optional` flag to indicate you will handle errors gracefully

### Computed Function Flags

```python
@dag.computed(dag.Input)        # This function can be permanently set
@dag.computed(dag.Overridable)  # This function can be temporarily overridden
@dag.computed(dag.Serialized)   # Serialization marker (no built-in persistence)
@dag.computed(dag.Persisted)    # == dag.Input | dag.Serialized
@dag.computed(dag.Optional)     # Return dag.NO_VALUE instead of raising exceptions
```

### Parser and Dependency Detection

The parser guesses at references to other computed functions starting from known roots (`self` and arguments):

- **Method invocations:** `self.Spot()`
- **Indirection:** `self.PairObject().Spot()`
- **Registry lookups:** `self.registry['FX/MarketEnv'].CalculationDate()`
- **Expressions:** `self.registry['FXPairs/EURUSD'].Spot.override(1.4)`
- **Loops:** `[inst.Price() for inst in self.Instruments()]`
- **Predication:** `self.A() if self.UseA() else self.UseB()`
- **Star args:** `self.A(*self.Args())`

**Runtime Dependencies (untracked mode):**
- The DAG throws an exception if you call a computed function **on `self`** that wasn't detected at parse time (cross-object calls on other models can't be resolved statically, so they are tracked at runtime instead of rejected)
- Without this check, you'd miss a dependency and get invalid cached results
- Use `dag.untracked()` only if you're certain you don't want a dependency tracked
- Do not use it to work around exceptions

### State Management

**Set Values (enabled by `dag.Input`):**
- The DAG tracks state changes to decide what nodes need recalculation
- Instead of assigning to member variables, you set computed functions:
  ```python
  o.Strike.set(1.4)
  ```

**Overrides (enabled by `dag.Overridable`):**
- An override is a temporary change or expresses a change from the original state
- Designed for computing risk, editing objects, what-if scenarios
- A `dag.scenario()` call defines the scope of an override:
  ```python
  with dag.scenario():
      o.Spot.override(spot + eps)
      priceUp = o.Price()
  # Override automatically reverts here
  ```

**Why differentiate set values and overrides - Intent:**
- `set` implies a **permanent** change - you can't take it off
- `override` indicates a **temporary** change - reverts when scenario exits
- Overrides can be nested arbitrarily
- Overrides hold a hard reference to the object (prevents garbage collection during override)
- Override sets can be captured, serialized, and reapplied independently
- Leaving a scenario puts back the results its overrides displaced, so a bump-and-reval costs one valuation and the base values stay cached. A result is not put back if anything it depends on was set, cleared, invalidated or released while the scenario was active
- `dag.apply_overrides(...)` applies its overrides when the returned scenario is entered, not when it is created

### Inverse Functions

For expressing mutual dependencies (e.g., Spot == ForwardCurve[SpotDate]):

```python
def spotChange(self, newSpot):
    return [dag.NodeChange(self.FwdCurve, shift(self.FwdCurve(), newSpot - self.Spot()))]

@dag.computed(inverse=spotChange)
def Spot(self):
    return self.FwdCurve()[self.SpotDate()]
```

- Instead of applying the value directly, DAG calls the inverse function expecting NodeChange operations
- Think of it as the inverse function
- Must be a pure function - can inspect but not change state
- Never override or set computed functions during its execution

### Watches

- Watches **lazily notify** about recalculation needs
- Cannot be used to intercept the flow of control
- Notification mechanism to enable updates to external views (like UIs)
- Are lazy and cumulative - only one notification per traversal
- **Callbacks are weakly held** - bound methods are held via `WeakMethod` (the watch dies with its owner); plain functions/lambdas need a strong reference somewhere
- Dispatched on demand using `dag.flush()`
- Callbacks must evaluate the node if they expect to be called again (otherwise node stays dirty)

### Branches

**Scenarios vs Branches:**
- **Scenarios** allow you to temporarily change the current state of the graph
- **Branches** allow multiple parallel states of the graph to coexist (used sequentially within a single thread)

**Single-threaded:** scenarios and branches are single-threaded. While one is active on a thread, evaluating or mutating the DAG from another thread raises `ConcurrentScenarioError` (fail-fast) rather than returning cache-poisoned values, enforced by a scenario-ownership guard in `DagManager`. They are not a mechanism for parallel cross-thread computation.

**Branch Characteristics:**
- The DAG implements branches efficiently by sharing nodes across branches where possible
- Branches behave like scenarios - they can be nested
- A branch inherits overrides from its parent (search path for finding nodes)
- When calculating a node, it's automatically copied into a branch if any dependency is modified (**copy on write** semantics)

**Imperative Use:**
```python
with dag.branch() as b1:
    o.Strike.override(1.4)
    with b1: print(o.Price())  # Uses overridden strike

with dag.branch() as b2:
    o.Strike.override(1.5)
    with b2: print(o.Price())  # Uses different override
```

**On-Graph Branches:**
- Allow changing state while computing in a safe fashion
- A computed function can create a branch (new world state) automatically inheriting current state + modifications

### When to Use the DAG

**Memory Overhead:**
- A node costs about 470 bytes (measured on CPython 3.9: the node, its key, and its entries in the registry), plus its cached value and one set per node that has edges
- A cached read costs about 0.9 µs, against about 0.05 µs for a plain method call; `set()` on an existing node about 1.6 µs

**Best Practices:**
- **Don't use DAG computed functions for trivial computations** - use plain Python functions for abstraction
- **Bad:** A computed function to get an attribute: `def attr(self, a): return self.Data()[a]`
- **Good:** Return the data and access directly, or return a lambda
- **Instead of many small related attributes,** create an object and have "fat nodes":
  ```python
  @dag.computed(dag.Persisted)
  def Data(self):
      return DataType(self.a, self.b)  # One node instead of two
  ```
- **Computed functions cache based on arguments** - each unique value creates a node
  - Defaults are filled in first, so `Rate()` and `Rate('1Y')` are one node when `'1Y'` is the default
  - Arguments are compared the way dict keys are (as in `functools.lru_cache`): `1`, `1.0` and `True` are the same argument
- **Use lambdas as return values** to avoid creating excessive parameterized nodes

---

## Important Implementation Details

### Weak References
Watch callbacks are weakly held. Bound methods are held via `weakref.WeakMethod`,
so `computed_func.watch(self._on_change)` works directly and the subscription
dies with its owner. Plain functions/lambdas/closures still need a strong
reference somewhere for as long as the watch should live. Use
`computed_func.unwatch(callback)` to remove a subscription explicitly.

### Node States
Nodes can be: `INVALID`, `EVALUATING`, `VALID`, `ERROR`

### Dependency Depth
Evaluation follows dependencies with ordinary Python calls, about three stack
frames per node, so a chain deeper than roughly a third of
`sys.getrecursionlimit()` cannot be evaluated. It raises one
`RecursionDepthError` (a subclass of `EvaluationError`) that names the limit,
and `Optional` does not turn it into `NO_VALUE`.

### Locking
Node state is guarded by one module-level lock (`_pycore._state_lock`), held only
for state transitions and never while a computed function runs. A cached read
takes no lock. Invalidation never waits for a lock, because it can run from a
garbage-collection callback.

### Cycle Detection
Cycles are detected during evaluation and raise `CycleError` (wrapped in `EvaluationError`). Mutually-dependent nodes evaluated from two threads are caught by a wait-for-graph check and also raise `CycleError` instead of deadlocking.
