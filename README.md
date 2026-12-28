# DAG

A dependency tracking and memoization framework for Python, inspired by functional reactive programming patterns used in quantitative finance.

## Features

- **Automatic Dependency Tracking**: Dependencies between functions are tracked automatically at runtime
- **Intelligent Memoization**: Results are cached and automatically invalidated when dependencies change
- **Reactive Updates**: Watch computed functions and get notified when values change
- **Scenario Analysis**: Use scenarios and branches for temporary "what-if" calculations
- **UI Bindings**: Built-in support for Tkinter and web-based reactive UIs

## Installation

```bash
pip install dag-framework
```

Or install from source:

```bash
git clone https://github.com/beeblebroxz/dag.git
cd dag
pip install -e .
```

## Quick Start

```python
import dag

class PriceCalculator(dag.Model):
    @dag.computed(dag.Input)
    def Quantity(self):
        return 100

    @dag.computed(dag.Input)
    def UnitPrice(self):
        return 9.99

    @dag.computed
    def Total(self):
        return self.Quantity() * self.UnitPrice()

    @dag.computed
    def TotalWithTax(self):
        return self.Total() * 1.08

# Create calculator
calc = PriceCalculator()

print(calc.Total())          # 999.0
print(calc.TotalWithTax()) # 1078.92

# Change a value - dependents automatically recompute
calc.Quantity.set(200)
print(calc.Total())          # 1998.0
print(calc.TotalWithTax()) # 2157.84
```

## Core Concepts

### Computed Functions

Computed functions are methods decorated with `@dag.computed`. They:
- Automatically track which other computed functions they depend on
- Cache their results until dependencies change
- Can be marked with flags for special behavior

```python
@dag.computed              # Basic computed function - computed and cached
@dag.computed(dag.Input)   # Can be permanently changed with set()
@dag.computed(dag.Overridable) # Can be temporarily changed in a scenario
@dag.computed(dag.Optional)  # Returns dag.NO_VALUE instead of raising
```

### Dependency Graph

When computed functions call other computed functions, dependencies are automatically tracked:

```python
class Option(dag.Model):
    @dag.computed(dag.Overridable)
    def Spot(self):
        return 100.0

    @dag.computed(dag.Input)
    def Strike(self):
        return 100.0

    @dag.computed
    def Intrinsic(self):
        # Automatically depends on Spot() and Strike()
        return max(0, self.Spot() - self.Strike())
```

When `Spot` or `Strike` changes, `Intrinsic` is automatically invalidated and will recompute on next access.

### Scenarios and Overrides

Use scenarios for temporary "what-if" calculations:

```python
opt = Option()
print(opt.Intrinsic())  # 0.0

with dag.scenario():
    opt.Spot.override(120.0)
    print(opt.Intrinsic())  # 20.0 (temporary)

print(opt.Intrinsic())  # 0.0 (reverted)
```

Leaving a scenario puts back the results its overrides displaced, so the last
line above reads a cached value: a bump-and-reval costs one valuation, not
two. A result is recomputed instead if anything it depends on was set,
cleared, invalidated or released while the scenario was active.

> **Concurrency:** scenarios (and branches) are single-threaded. While one is
> active on a thread, evaluating or mutating the DAG from another thread raises
> `ConcurrentScenarioError` instead of risking inconsistent (cache-poisoned)
> results. Run independent what-if calculations sequentially. Plain evaluation
> may happen from multiple threads; if two threads' evaluations turn out to
> depend on each other, the DAG raises `CycleError` instead of deadlocking.

### Watches

Watch computed functions to be notified when they change:

```python
def on_change(node):
    print(f"{node.method_name} changed!")

# Evaluate once so the DAG learns that Total depends on Quantity.
calc.Total()
calc.Total.watch(on_change)

calc.Quantity.set(50)
dag.flush()  # Triggers: "Total changed!" (once per change)
```

Watches fire **once per change** and are dispatched by `dag.flush()`. To be
notified again, the callback must re-evaluate the node (reading its value
re-arms the watch); and the watched function must have been evaluated at least
once so the DAG knows its dependencies.

Callbacks are weakly held, so a watch never keeps its owner alive. Bound
methods may be passed directly (`calc.Total.watch(self._on_change)`) — the
subscription dies with the owning object. Plain functions, lambdas, and
closures need a live reference somewhere for as long as the watch should
fire. Remove a watch explicitly with `calc.Total.unwatch(on_change)`.

## UI Bindings

### Tkinter

```python
from dag.ui import DagApp, BoundEntry, BoundLabel

app = DagApp("Calculator")
calc = PriceCalculator()

# Two-way binding: entry <-> computed function
entry = BoundEntry(app.root, cell=calc.Quantity, app=app)

# One-way binding: computed function -> label (auto-updates)
label = BoundLabel(app.root, cell=calc.Total, app=app)

app.run()
```

### Web UI

```python
# Run the option pricer example
python examples/option_pricer_web.py
# Open http://localhost:8000
```

## Examples

### Calculator
```bash
python examples/calculator.py
```

### Black-Scholes Option Pricer (Tkinter)
```bash
python examples/option_pricer.py
```

### Black-Scholes Option Pricer (Web)
```bash
python examples/option_pricer_web.py
```

## Advanced Features

### Parameterized Computed Functions

Computed functions can take parameters:

```python
class Portfolio(dag.Model):
    @dag.computed(dag.Input)
    def Price(self, ticker):
        return {"AAPL": 150, "GOOGL": 140}.get(ticker, 0)

    @dag.computed
    def TotalValue(self):
        return self.Price("AAPL") + self.Price("GOOGL")
```

Each distinct argument value gets its own node. To set, override, watch, or
clear a specific parameterization, pass the call arguments after the
value/callback:

```python
p = Portfolio()
p.Price.set(155.0, "AAPL")   # targets the Price("AAPL") node
p.TotalValue()                # 295.0
```

Two calls are the same node when their arguments are equal once defaults are
filled in: with `def Rate(self, tenor="1Y")`, `Rate()` and `Rate("1Y")` share
one cached value and one `set`. Arguments are compared the way dict keys are,
so `1`, `1.0` and `True` are also one argument.

Evaluation follows dependencies with ordinary Python calls, about three stack
frames per node. A chain deeper than roughly a third of
`sys.getrecursionlimit()` (a parameterized cell that calls itself with `n - 1`
a few hundred times, say) raises `dag.RecursionDepthError`; raise the limit, or
iterate inside one computed function.

### Registry Pattern

Create indexed collections of objects:

```python
class Instrument(dag.Model):
    @dag.computed(dag.Input)
    def Price(self):
        return 0.0

registry = dag.Registry()
registry.register('Instrument', Instrument)

# Create instances stored at a path...
aapl = registry.new('Instrument', '/AAPL')
aapl.Price.set(150.0)

# ...and look them up by path later.
assert registry['/AAPL'].Price() == 150.0
```

### Branches

Branches are persistent override scopes that coexist and can be re-entered
(single-threaded, like scenarios — see the concurrency note above):

```python
stressed_branch = dag.Branch()

with stressed_branch:
    model.Volatility.override(0.5)
    stressed_price = model.Price()

with stressed_branch:
    stressed_price_again = model.Price()  # same branch overrides still apply
```

### Untracked Mode

The DAG enforces that calls to computed functions on `self` were declared by
static parsing. Cross-object calls cannot be fully resolved statically, so they
are accepted and tracked at runtime. Use `dag.untracked(...)` only for
intentional calls that should not become dependencies of the caller.

```python
result = dag.untracked(lambda: model.Compute())
```

### Dependency Parsing

The parser follows calls rooted at `self` and function arguments through
aliases, call chains, registry subscripts, loops, comprehensions, conditionals,
and starred arguments. `dag.parse_dependency_result(func)` returns structured
`DependencyPath` values and an explicit `ParseStatus`; the compatibility API
`dag.parse_dependencies(func)` continues to return a name set or `None` when
source is unavailable.

Each computed descriptor exposes `dependency_paths` and
`dependency_parse_result` for diagnostics and tooling.

## API Reference

### Decorators
- `@dag.computed` - Mark a method as a computed function
- `@dag.computed(dag.Input)` - Allow permanent value changes
- `@dag.computed(dag.Overridable)` - Allow temporary overrides
- `@dag.computed(dag.Optional)` - Return `dag.NO_VALUE` on errors (the
  result is cached like any other; call `func.invalidate()` to retry).
  `UntrackedError` and `CycleError` still raise, since they report a
  mistake in the model rather than a failed calculation

### Computed Function Methods
- `func(*args)` - Get the current value
- `func.set(value, *args)` - Set a permanent value (requires Input)
- `func.override(value, *args)` - Set a temporary value (requires Overridable)
- `func.clearValue(*args)` - Clear a set value, reverting to the computed value
- `func.invalidate(*args)` - Force a recompute on next evaluation (refresh
  hook for cells that read external data)
- `func.watch(callback, *args)` - Watch for changes
- `func.unwatch(callback, *args)` - Remove a watch callback

For parameterized computed functions, `*args` selects the parameterization,
e.g. `obj.Price.set(155.0, "AAPL")`.

### Context Managers
- `dag.scenario()` - Create a scenario for temporary overrides
- `dag.branch()` - Create an independent graph branch
- `dag.untracked(fn)` - Execute without dependency tracking

### Functions
- `dag.flush()` - Dispatch pending notifications
- `dag.reset()` - Reset the DAG (for testing)
- `dag.parse_dependency_result(func)` - Return structured dependency paths and parse status

## Testing

```bash
pip install -e ".[dev]"
pytest
```

Set `DAG_RUN_UI_TESTS=1` to enable the Tkinter UI tests in environments where
Tk can open windows safely.

To measure the framework's own cost (reads, node creation, `set()`,
scenarios and a trading-book workload):

```bash
python benchmarks/core_benchmark.py
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
