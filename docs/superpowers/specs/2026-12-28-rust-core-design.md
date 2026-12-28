# Design: a Rust core behind the Python API

- **Date:** 2026-12-28
- **Status:** Approved 2026-12-28. Phase 1 (benchmarks and seam) is done; see
  [the plan](../plans/2026-12-28-rust-core.md). No Rust yet.
- **Scope:** `dag/core.py` moves to a native extension. The public API, the
  decorators, the parser, `Model`/`Registry`, `Branch`/`OverrideSet` and the
  UI bindings stay in Python and keep their behaviour.

## Problem

For cheap cells, dag's own bookkeeping is most of the cost. Measured at
`a9d46d2` (CPython 3.13.18, shared 4-vCPU cloud container, best of 5):

| | dag | The same maths in plain Python |
|---|---:|---:|
| Cached read `obj.Cell()` | 0.45 µs | 0.03 µs (a method call) |
| First evaluation of a node | 6.7–7.1 µs | |
| Recompute of an existing node | 3.9–4.1 µs | |
| `set()` that invalidates 2 dependents | 4.6–4.8 µs | |
| Spot change, 2,000 positions revalued | 10.9 ms | 0.23 ms |
| Bump-and-reval in a scenario, 2,000 positions | 30.5 ms | 0.23 ms |

The 2026-11-09 review took the cheap wins (467 bytes a node, lock-free cached
read). What is left is interpreter cost per dict lookup, set update, lock and
frame: `evaluate`, `get_or_create_node`, `_mark_stale_in_scenario` and
`dict.get` head every profile. The `lattice` findings in that review are the
same costs seen from a real workload (node creation on first read, cached
reads in a sum over positions, `set()` when recording trades).

## The same costs in `lattice`

`lattice` (at `3f4cf34`) is the pricing and trading library built on dag.
Its 510 tests pass against dag at `a9d46d2`. A workload of 20 books, 250
symbols and 20,000 trades, and a 200-option book, on the same machine. The
split is cProfile's own time by source file; "other" is built-ins and the
standard library, most of it `dict`, `set` and lock calls made from dag:

| | Time | In dag | In lattice | Other |
|---|---:|---:|---:|---:|
| Record 20,000 trades | 1,036 ms | 59% | 13% | 28% |
| First read of 6 summary values on 20 books | 328 ms | 76% | 4% | 20% |
| Re-read, nothing changed | 0.1 ms | | | |
| 50 price ticks, each followed by 3 values on 20 books | 957 ms | 63% | 12% | 25% |
| 200-option book: delta, gamma, vega, first time | 54 ms | 72% | 6% | 22% |
| 20 spot ticks, each followed by 3 Greeks and P&L | 20.5 ms | 68% | 10% | 21% |
| Every predefined stress scenario on that book | 297 ms | 71% | 4% | 25% |

So in the real workload dag's bookkeeping is 60–75% of the time before
counting the built-ins it calls, and the dominant operations are the ones the
prototype speeds up most: node creation, `set()`, recompute and scenarios.
Cached re-reads are already negligible there.

## What a native core buys: a measured floor

A throwaway PyO3 prototype (about 250 lines, not in the repository) with nodes
in a flat array, integer node ids for edges, and a class-level descriptor so
that `obj.Cell()` works as it does today:

| | dag | Prototype | Ratio |
|---|---:|---:|---:|
| Cached read `obj.Cell()` | 0.45 µs | 0.17 µs | 2.7x |
| Cached read, cell object already in hand | 0.27 µs | 0.06 µs | 4.5x |
| First evaluation of a node | 7.1 µs | 0.43 µs | 16x |
| Recompute of an existing node | 4.1 µs | 0.44 µs | 9x |
| `set()` that invalidates 2 dependents | 4.8 µs | 0.31 µs | 15x |
| Spot change, 2,000 positions | 10.9 ms | 0.99 ms | 11x |

- The prototype has **no** thread safety, scenarios, stash, weak references,
  parameterized cells, static dependency check, watches or error states. It
  is a floor for the bookkeeping, not a forecast for the finished core.
- Built against the stable ABI (`abi3-py39`, one wheel per platform for every
  Python version) the same numbers are about 8% slower: 0.18 µs, 0.46 µs,
  0.48 µs, 0.34 µs.
- The cached read through `obj.Cell()` gains least, because two thirds of it
  is the attribute lookup and the bound object that Python makes for every
  call. See "The read path" below.

## Goals

1. Every test in `tests/` passes against the Rust core, unchanged except
   where a test reaches into private state (see "Private state in tests").
2. No change to the public API in `dag/__init__.py` or to documented
   behaviour in `README.md` and `CLAUDE.md`.
3. `pip install dag-framework` works without a Rust toolchain on Linux, macOS
   and Windows, and without a wheel at all (pure-Python fallback).
4. Benchmark gates, on a checked-in harness, against the Python core on the
   same machine and Python:
   - first evaluation, recompute and `set()`: at least 5x
   - cached read through `obj.Cell()`: at least 2x
   - bump-and-reval in a scenario: at least 5x
   - memory per node: no worse than today
   - `lattice`: its test suite passes, and its trade-recording and
     price-tick workloads are at least 2x faster end to end
5. A failure in the native core is a Python exception, never a crash.

## Non-goals

- Running computed functions in Rust, or in parallel. Cell bodies stay
  Python and hold the GIL.
- Scenarios or branches that can be used from several threads at once. They
  stay single-threaded and fail fast, as designed on 2026-05-26.
- Free-threaded CPython (3.13t). The extension declares that it needs the
  GIL.
- Persistence, and a link to LiveTable. Both come later; the node-id design
  here is chosen so that a LiveTable source can become a node kind without
  another rewrite.
- Changing semantics that are arguably wrong today. A port that also
  "fixes" behaviour cannot use the existing tests as its oracle.

## Design

### Layout

```
dag/
  core.py          # chooses the backend, re-exports the same names as today
  _pycore.py       # today's core.py, unchanged in behaviour
  _native.*.so     # the Rust extension (PyO3, built with maturin)
rust/
  Cargo.toml
  src/lib.rs       # module, Python-facing classes
  src/graph.rs     # nodes, edges, registry, states
  src/eval.rs      # evaluate, settle, cycle and wait handling
  src/walk.rs      # invalidation walks
  src/stash.rs     # scenario layers, stash and restore
```

- **Backend choice:** at import. `DAG_CORE=python` or `DAG_CORE=rust` forces
  one; unset means Rust when the extension imports and Python otherwise.
  `dag.core_backend()` returns the name. Forcing `rust` without the extension
  is an `ImportError`.
- **Build:** maturin with a mixed Python/Rust layout replaces setuptools.
  Stable-ABI wheels (`abi3-py39`): one per platform, not one per Python
  version. The sdist builds with a Rust toolchain if present and falls back
  to pure Python if not (to be confirmed in the plan: maturin has no optional
  extension, so the fallback may have to be a separate `py3-none-any` wheel
  published alongside).

### The seam (done first, in Python)

Today other modules reach into the core: `decorators.py` reads
`dag._nodes` directly, `__init__.py` iterates `mgr._nodes.items()`,
`state.py` reads `ctx._tweaks`, and `Scenario` is defined inside `core.py`.

Before any Rust, the core gets a narrow interface that both backends
implement, and everything outside the core uses only that:

| Operation | Used by |
|---|---|
| `node_for(obj, descriptor, args)` → node handle, creating it | accessor |
| `evaluate(handle)` | accessor `__call__` |
| `set_value`, `clear_value`, `invalidate` | accessor, `NodeChange` |
| `override(scenario, handle, value)`, `defer_override` | accessor, `Branch`, `OverrideSet` |
| `enter(scenario)`, `exit(scenario)` | `Scenario` |
| `overrides_in_effect()` | `get_overrides` |
| `enter_untracked`, `exit_untracked` | `untracked` |
| `watch`, `unwatch`, `flush` | accessor, UI bindings |
| `nodes()`, and on a handle: `key`, `method_name`, `state`, `value`, `inputs`, `outputs`, `obj_ref` | diagnostics in `__init__.py`, watch callbacks, tests |
| `reset()` | `dag.reset` |
| `accessor._node` (the node or `None`, without creating it) and `node.has_set_value` | `lattice` (`workflows/activities.py`) |
| `Model._computed_functions_`, and `flags` and `func` on a descriptor | `lattice` (store, workflows, UI); these are in `decorators.py` and `model.py`, which do not move |

`Node`, `NodeKey`, `NodeState`, `DagManager` and `Scenario` stay importable
from `dag` and `dag.core`. This step changes no behaviour and is worth having
even if the Rust core is never finished.

### Nodes and edges

- **Storage:** nodes live in one slab (a `Vec` with a free list). A node id
  is a slot index plus a generation, so a handle held by Python (a stash, a
  scenario's override list, a watch) that outlives its node is detected
  rather than reading a reused slot.
- **Edges:** `inputs` and `outputs` are small vectors of node ids, empty
  until first used. Walking an edge is an array index: no hashing, no call
  into Python.
- **Per node:** state, flags, value, set value, error, the weak reference to
  its object, the function, static dependencies, evaluating thread,
  invalidation count. Values stay ordinary Python objects.
- **Registry:**
  - unparameterized cells: object id → per-object table → slot per
    descriptor (each descriptor is numbered when its class is created). An
    integer lookup.
  - parameterized cells: one Python `dict` per (object, cell), keyed by the
    normalized argument tuple. Argument hashing and equality keep Python's
    rules exactly (`1`, `1.0` and `True` are one argument).
- **Object lifetime:** one weak reference per object, as now. Its callback
  removes the object's nodes, detaches their edges, lets a node being
  evaluated on this thread adopt the dead nodes' inputs, drops stashes, and
  invalidates dependents: the behaviour of `_cleanup_object_nodes`.
- **Python-facing `Node`:** a small native class wrapping a node id, made on
  demand. `inputs` and `outputs` return sets of `NodeKey`, as today.

### The read path

`obj.Cell()` is: find the descriptor on the class, call its `__get__`, which
allocates a bound object, then call that. dag's public API (`obj.Cell.set`,
`.override`, `.watch`) needs the bound object, so it cannot be skipped.

- The descriptor and the bound object become native. That is the 0.45 →
  0.17 µs in the table.
- The bound object is not cached on the model: it would form a reference
  cycle with it, and models would then be freed by the cycle collector
  instead of at once, which changes when nodes are released.
- Code that reads one cell in a loop can hold the bound object
  (`cell = obj.Cell`) and pay 0.06 µs. This already works today and needs
  only documenting.

### Evaluation

The order of steps in `DagManager.evaluate` is kept: scenario-owner check,
record the dependency on the caller (with the static check for same-object
calls), override, set value, valid result, then the slow path (cycle on this
thread, wait for another thread, mark EVALUATING, call the function, settle,
finalize dependencies, mark as computed-in-scenario).

- **Per-thread state** (evaluation stack, dependencies discovered so far,
  overrides, untracked callers) is a Rust thread-local.
- **Errors:** `EvaluationError`, `CycleError`, `UntrackedError`,
  `RecursionDepthError` and `ConcurrentScenarioError` are the existing Python
  classes, raised with the same messages and causes. `Optional` behaves as
  now, including not swallowing model errors.
- **Depth:** the Python core uses about three Python frames a node; the
  native core uses one, plus native stack. The core counts its own depth and
  raises `RecursionDepthError` at the depth today's rule gives (about a third
  of `sys.getrecursionlimit()`), so the documented limit does not move and
  the native stack is never the first thing to run out. On Python 3.13 the
  prototype got a clean `RecursionError` at depth 20,000; older versions have
  no such guard, so the bound has to be tested per version and on a
  non-main thread, where macOS gives 512 KB of stack.

### Concurrency

The Python core is correct under the GIL only through care: `_state_lock`,
`_flip_lock`, `_stash_lock`, `_nodes_lock`, a list of walks in progress, and
several "nothing here may allocate" rules, because an allocation can run the
garbage collector, which can release a model and start a walk on the same
thread.

The native core holds the GIL and has one rule instead:

> No Python code runs while the graph is borrowed.

Python code runs when the core calls a cell's function, hashes or compares
arguments, runs a watch callback, or drops the last reference to an object
(`__del__`, weak-reference callbacks). So:

- The graph sits in one `RefCell`-like cell. Each operation borrows it,
  works, and releases it before calling out. Objects to be dropped are
  collected and dropped after the release.
- Rust bookkeeping allocates no Python objects, so the collector cannot run
  in the middle of it. The "must not allocate" rules disappear.
- A walk, a stash or a restore is therefore one uninterrupted step as seen
  from every other thread. Expected consequences, each to be confirmed by
  `tests/test_concurrency.py` and not assumed:
  - `_flip_lock`, `_stash_lock`, `_nodes_lock` and the walks-in-progress
    list have no counterpart.
  - "pass through an INVALID node while another walk runs" has no
    counterpart.
- **What stays**, because a cell's function runs with the graph released and
  other threads can act meanwhile:
  - the invalidation count and `_settle` (a result computed from an input
    that changed under it is discarded)
  - installing the output edge before the caller reads the value
  - waiting for a node another thread is evaluating, with the wait-for
    check that raises `CycleError` instead of deadlocking. The wait releases
    the GIL.
  - input inheritance for a node that is evaluating on this thread when a
    walk resets what it consumed (on-graph scenarios, temporary models)
  - the scenario-owner guard
- **Breaking the rule is loud:** a re-entrant borrow raises a Python
  `RuntimeError` naming the operation. It does not corrupt the graph. A
  debug build asserts it at every call-out.

### Scenarios, branches and the stash

- `Scenario` stays a Python class with the same attributes callers use
  (`layer_id`, `add_tweak`, `defer_tweak`, context manager). Its overrides
  and its stash live in the core, keyed by node id.
- Overrides stay per thread, as now, including the case of a scenario that
  is given overrides without being entered.
- Stash and restore keep today's rules exactly: what is stashed, the
  `_COMPUTED_IN_SCENARIO` and `_NOT_KEPT` markers, comparison of what each
  input showed **by identity**, inputs restored before dependents, no restore
  when scenarios exit out of order, and the extra input edges a node keeps
  while its earlier result may still be put back.
- `Branch`, `BranchScenario`, `OverrideSet`, `get_overrides` and
  `apply_overrides` stay in `state.py` on top of the seam.

### Watches

The subscription table (weak references to callbacks, `WeakMethod` for bound
methods) and `flush` stay in Python: they are not hot and they run user code.
The core keeps a "watched" bit per node and the set of watched nodes that
changed since the last flush.

## Private state in tests

About 120 lines in `tests/` touch core internals (most in
`test_concurrency.py` and `test_edge_cases.py`): `_nodes` (8 uses), `_walks`
(6), `_state_lock` (4), `_invalidation_count` (4), `_subscriptions`,
`_scenario_owner`, and a dozen others once or twice.

- Tests that only **read** internals (`_nodes`, `_object_nodes`,
  `_scenario_owner`, `_subscriptions`, a node's `_state` or `_value`) move to
  the seam's read-only views and run against both backends.
- Tests that **drive** an internal to force an interleaving (`_state_lock`,
  `_walks`, `_invalidation_count`) are split: the behaviour they protect gets
  a backend-neutral test built on events and threads, and the original stays
  as a Python-core-only test.
- Each such change is listed in the plan with the behaviour it protects, so
  that no regression test from the 2026-11-09 review is lost.

## Testing

- CI runs the whole suite once per backend (`DAG_CORE`), on the existing
  matrix.
- A new randomized differential test drives both backends in one process
  with the same random sequence of operations (evaluate, set, clear,
  invalidate, override in nested scenarios, release objects) over a random
  model, and compares values, evaluation counts and edges after every step.
- Rust unit tests for the slab, the walk and the stash, without Python.
- Threaded tests run under a small switch interval to widen the windows,
  as the current ones do.
- `benchmarks/core_benchmark.py` is checked in first, against the Python
  core, with the environment recorded in its output. The gates above are
  read from it.

## Phases

Each phase ends with the suite green on the Python core, and on the Rust core
for the listed files.

1. **Benchmarks and seam.** Check in the benchmark harness. Introduce the
   backend interface in Python and move every caller onto it. No Rust.
2. **Build and single-threaded core.** maturin layout, CI building wheels,
   backend choice. Nodes, edges, evaluation, set/clear/invalidate, cycles,
   `Optional`, errors, untracked, static check, object release, watches.
   `test_basic`, `test_cycles`, `test_deps`, `test_parameterized`,
   `test_registry`, `test_untracked`, `test_watch`, `test_inverse`,
   `test_edge_cases`.
3. **Scenarios, branches, stash and restore.** `test_state`,
   `test_scenario_restore`, `test_option_pricer`, `test_ui_bindings`.
4. **Threads.** Waiting, wait-for cycles, settle, the owner guard.
   `test_concurrency`. The differential test.
5. **Release.** Wheels for Linux, macOS and Windows; fallback path tested by
   installing without the extension; gates checked; Rust becomes the default.
   Docs: `README.md` (install, backend choice, held cell objects),
   `CLAUDE.md` (structure, locking section rewritten, measured costs).

Rust is opt-in (`DAG_CORE=rust`) until phase 5.

## Risks

- **Two cores.** Every later change has to be made twice, or the Python core
  becomes a fallback that is no longer trusted. The differential test is what
  keeps them honest. See open question 1.
- **Concurrency is re-proved, not ported.** The simplification argued above
  is an argument. If a test shows a window it missed, the affected Python
  mechanism is ported as is.
- **The stash is the subtlest code in the library** and the newest (2026-11).
  It is ported last among the single-threaded work, with its 965 lines of
  tests and the differential test over nested scenarios.
- **Crashes replace exceptions.** A Rust panic is caught at the boundary and
  raised as a Python exception; a stack overflow is not catchable, hence the
  depth bound. No `unsafe` beyond what PyO3 requires.
- **Packaging.** dag stops being pure Python: wheels to build and publish,
  and a platform without a wheel silently gets the slower core.
  `dag.core_backend()` makes that visible.
- **Gains are bounded by the cells.** A model whose cells do real work
  (a Black-Scholes price is about 1 µs of maths) sees less than the table
  suggests. The gates are on bookkeeping, and the release decision should
  also look at `lattice`.

## Alternatives considered

- **More Python tuning.** The review did the structural work; what remains
  is the interpreter's per-operation cost.
- **Compiling `core.py` with mypyc or Cython.** One codebase, but the
  locking relies on exact interpreter behaviour (when the collector can run,
  what is atomic), which compiled code changes. Not measured.
- **Only the walk and the edge sets in Rust.** Evaluation and node creation,
  the two largest costs for `lattice`, would stay in Python, and every call
  would cross the boundary.
- **A core shared with LiveTable from the start.** The right direction, but
  it couples two releases before either side's interface is known. The node
  id and slab here are meant to make it an addition later.

## Open questions

1. **How long does the Python core live?** Proposed: kept and tested for at
   least one release after Rust becomes the default, then decided on
   evidence (how often the fallback is used, how much it costs to keep in
   step).
2. **Answered 2026-12-28: `lattice` barely touches private state.** Outside
   the public API it uses only `accessor._node`, `node.has_set_value`,
   `Model._computed_functions_` and a descriptor's `flags` and `func`; all
   are listed in the seam. Its tests use `dag.reset` and nothing private.
   The workload above goes into the benchmark harness, and the release gate
   adds: `lattice`'s suite passes on the Rust core, and "record 20,000
   trades" and "50 price ticks" are each at least 2x faster end to end.
3. **Minimum Python.** `pyproject.toml` says 3.9. The PyO3 release has to
   support 3.9 with the stable ABI; LiveTable is on PyO3 0.22, which does.
   Using the same PyO3 version in both keeps the later link simple.
4. **Is 2x on the cached read enough?** Going further means skipping the
   bound object, for example `dag.read(obj, "Cell")` or generated
   `obj.Cell_()` methods: an API addition, left out here.
