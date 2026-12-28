"""Benchmarks for the dag core.

Measures the bookkeeping the core adds around computed functions: reads,
node creation, set(), recomputation and scenarios, then a trading-book
workload modelled on how the `lattice` library uses dag. The cells do almost
no work of their own, so the numbers are the framework's cost.

    python benchmarks/core_benchmark.py                 # full run, about 15 s
    python benchmarks/core_benchmark.py --quick         # small sizes, a few seconds
    python benchmarks/core_benchmark.py --json out.json # also write the results

Every run prints the environment it ran in. Compare two runs only when they
come from the same machine and Python: the absolute numbers move with both.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))

import dag  # noqa: E402


def backend() -> str:
    """The core in use; versions before the backend switch are all Python."""
    name = getattr(dag, "core_backend", None)
    return name() if name is not None else "python"


def environment() -> Dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True, text=True, check=False,
        ).stdout.strip() or "unknown"
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        if commit != "unknown" and changed:
            commit += " plus uncommitted changes"
    except OSError:
        commit = "unknown"
    return {
        "backend": backend(),
        "commit": commit,
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
    }


# ---------------------------------------------------------------- models

class Leaf(dag.Model):
    """Three cells in a chain: V -> A -> B."""

    @dag.computed(dag.Input)
    def V(self):
        return 1.0

    @dag.computed
    def A(self):
        return self.V() * 2.0

    @dag.computed
    def B(self):
        return self.A() + self.V()


class Curve(dag.Model):
    """One parameterized cell."""

    @dag.computed(dag.Input)
    def Base(self):
        return 0.01

    @dag.computed
    def Rate(self, tenor):
        return self.Base() + tenor * 0.001


class FanOut(dag.Model):
    """One overridable input read by `size` cells and one total."""

    size = 2000

    @dag.computed(dag.Input | dag.Overridable)
    def Spot(self):
        return 100.0

    @dag.computed
    def Pos(self, i):
        return math.exp(-0.5 * ((self.Spot() - 90 - i % 20) / 15) ** 2)

    @dag.computed
    def Total(self):
        return sum(self.Pos(i) for i in range(self.size))


class Position(dag.Model):
    @dag.computed(dag.Input)
    def Quantity(self):
        return 0

    @dag.computed(dag.Input)
    def AvgPrice(self):
        return 0.0

    @dag.computed(dag.Input)
    def RealizedPnL(self):
        return 0.0

    @dag.computed(dag.Input | dag.Overridable)
    def MarketPrice(self):
        return self.AvgPrice()

    @dag.computed
    def MarketValue(self):
        return self.Quantity() * self.MarketPrice()

    @dag.computed
    def UnrealizedPnL(self):
        return self.MarketValue() - self.Quantity() * self.AvgPrice()

    @dag.computed
    def IsFlat(self):
        return self.Quantity() == 0


class Trade(dag.Model):
    @dag.computed(dag.Input)
    def TradeId(self):
        return 0

    @dag.computed(dag.Input)
    def Symbol(self):
        return ""

    @dag.computed(dag.Input)
    def Quantity(self):
        return 0

    @dag.computed(dag.Input)
    def Price(self):
        return 0.0

    @dag.computed(dag.Input)
    def BuyerBookId(self):
        return ""

    @dag.computed(dag.Input)
    def SellerBookId(self):
        return ""


class Book(dag.Model):
    @dag.computed(dag.Input)
    def AllPositions(self):
        return []

    @dag.computed
    def Positions(self):
        return [pos for pos in self.AllPositions() if not pos.IsFlat()]

    @dag.computed
    def UnrealizedPnL(self):
        return sum(pos.UnrealizedPnL() for pos in self.Positions())

    @dag.computed
    def RealizedPnL(self):
        return sum(pos.RealizedPnL() for pos in self.AllPositions())

    @dag.computed
    def TotalPnL(self):
        return self.RealizedPnL() + self.UnrealizedPnL()

    @dag.computed
    def NetExposure(self):
        return sum(pos.MarketValue() for pos in self.Positions())

    @dag.computed
    def GrossExposure(self):
        return sum(abs(pos.MarketValue()) for pos in self.Positions())


class Desk:
    """Books, positions and trades: the shape of lattice's TradingSystem."""

    def __init__(self, books: int) -> None:
        self.books = [Book() for _ in range(books)]
        self.positions: Dict[Tuple[int, str], Position] = {}
        self.by_book: List[List[Position]] = [[] for _ in range(books)]
        self.by_symbol: Dict[str, List[Position]] = {}
        self.trades: List[Trade] = []

    def trade(self, buyer: int, seller: int, symbol: str, quantity: int, price: float) -> None:
        trade = Trade()
        trade.TradeId.set(len(self.trades) + 1)
        trade.Symbol.set(symbol)
        trade.Quantity.set(quantity)
        trade.Price.set(price)
        trade.BuyerBookId.set(str(buyer))
        trade.SellerBookId.set(str(seller))
        self.trades.append(trade)
        self._update(buyer, symbol, quantity, price)
        self._update(seller, symbol, -quantity, price)

    def _update(self, book: int, symbol: str, delta: int, price: float) -> None:
        pos = self.positions.get((book, symbol))
        if pos is None:
            pos = Position()
            pos.Quantity.set(delta)
            pos.AvgPrice.set(price)
            self.positions[(book, symbol)] = pos
            self.by_symbol.setdefault(symbol, []).append(pos)
            self.by_book[book].append(pos)
            self.books[book].AllPositions.set(list(self.by_book[book]))
            return
        old = pos.Quantity()
        new = old + delta
        if (old >= 0 and delta > 0) or (old <= 0 and delta < 0):
            cost = abs(old) * pos.AvgPrice() + abs(delta) * price
            pos.Quantity.set(new)
            pos.AvgPrice.set(cost / abs(new))
        else:
            closed = min(abs(old), abs(delta))
            direction = 1 if old > 0 else -1
            pos.RealizedPnL.set(
                pos.RealizedPnL() + closed * (price - pos.AvgPrice()) * direction
            )
            pos.Quantity.set(new)
            if new == 0:
                pos.AvgPrice.set(0.0)
            elif (old > 0) != (new > 0):
                pos.AvgPrice.set(price)

    def tick(self, symbol: str, price: float) -> None:
        for pos in self.by_symbol.get(symbol, ()):
            pos.MarketPrice.set(price)

    def read(self) -> float:
        total = 0.0
        for book in self.books:
            total += book.TotalPnL() + book.NetExposure() + book.GrossExposure()
        return total


# ---------------------------------------------------------------- timing

def per_call(func: Callable[[], Any], calls: int, repeats: int) -> float:
    """Best time of one call, in microseconds."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(calls):
            func()
        best = min(best, time.perf_counter() - start)
    return best / calls * 1e6


def best_of(run: Callable[[], Tuple[float, ...]], repeats: int) -> Tuple[float, ...]:
    """Run a multi-stage benchmark several times; keep each stage's best."""
    runs = [run() for _ in range(repeats)]
    return tuple(min(stage) for stage in zip(*runs))


def timed(func: Callable[[], Any]) -> float:
    start = time.perf_counter()
    func()
    return time.perf_counter() - start


# ---------------------------------------------------------------- cases

def bench_reads(calls: int, repeats: int) -> List[Tuple[str, float, str]]:
    dag.reset()
    leaf = Leaf()
    leaf.B()
    curve = Curve()
    curve.Rate(5)
    held = leaf.B

    class Plain:
        def value(self):
            return 5

    plain = Plain()
    return [
        ("plain method call (reference)", per_call(lambda: plain.value(), calls, repeats), "us"),
        ("cached read obj.Cell()", per_call(lambda: leaf.B(), calls, repeats), "us"),
        ("cached read, cell held (c = obj.Cell; c())", per_call(held, calls, repeats), "us"),
        ("read of a set input", per_call(lambda: leaf.V(), calls, repeats), "us"),
        ("cached read, parameterized", per_call(lambda: curve.Rate(5), calls, repeats), "us"),
    ]


def bench_objects(count: int, repeats: int) -> List[Tuple[str, float, str]]:
    def run() -> Tuple[float, ...]:
        dag.reset()
        gc.collect()
        leaves = [Leaf() for _ in range(count)]
        first = timed(lambda: [leaf.B() for leaf in leaves])
        again = timed(lambda: [leaf.B() for leaf in leaves])
        sets = timed(lambda: [leaf.V.set(2.0) for leaf in leaves])
        recompute = timed(lambda: [leaf.B() for leaf in leaves])

        fresh = [Leaf() for _ in range(count)]
        new_sets = timed(lambda: [leaf.V.set(2.0) for leaf in fresh])

        def release() -> None:
            leaves.clear()
            fresh.clear()
            gc.collect()

        released = timed(release)
        return (
            first / count / 3 * 1e6,
            again / count * 1e6,
            sets / count * 1e6,
            recompute / count / 2 * 1e6,
            new_sets / count * 1e6,
            released / (2 * count) * 1e6,
        )

    first, again, sets, recompute, new_sets, released = best_of(run, repeats)
    return [
        ("first evaluation, per node", first, "us"),
        ("cached read in a loop over objects", again, "us"),
        ("set() invalidating 2 dependents", sets, "us"),
        ("recompute, per node", recompute, "us"),
        ("set() on a new object", new_sets, "us"),
        ("release an object", released, "us"),
    ]


def bench_fan_out(size: int, rounds: int, repeats: int) -> List[Tuple[str, float, str]]:
    def run() -> Tuple[float, ...]:
        dag.reset()
        FanOut.size = size
        book = FanOut()
        book.Total()
        spot = [100.0]

        def tick() -> None:
            spot[0] += 1.0
            book.Spot.set(spot[0])
            book.Total()

        def bump() -> None:
            with dag.scenario():
                book.Spot.override(spot[0] + 1.0)
                book.Total()
            book.Total()

        ticks = timed(lambda: [tick() for _ in range(rounds)])
        bumps = timed(lambda: [bump() for _ in range(rounds)])
        return ticks / rounds * 1e3, bumps / rounds * 1e3

    ticks, bumps = best_of(run, repeats)
    return [
        (f"input change, {size} dependents revalued", ticks, "ms"),
        (f"bump-and-reval in a scenario, {size} dependents", bumps, "ms"),
    ]


def bench_desk(
    books: int, symbols: int, trades: int, ticks: int, repeats: int
) -> List[Tuple[str, float, str]]:
    def run() -> Tuple[float, ...]:
        dag.reset()
        gc.collect()
        desk = Desk(books)
        rng = random.Random(1)

        def record() -> None:
            for _ in range(trades):
                buyer, seller = rng.sample(range(books), 2)
                desk.trade(
                    buyer, seller, f"S{rng.randrange(symbols)}",
                    rng.randrange(1, 100), 50 + rng.random() * 50,
                )

        def tick_all() -> None:
            for _ in range(ticks):
                desk.tick(f"S{rng.randrange(symbols)}", 50 + rng.random() * 50)
                desk.read()

        recorded = timed(record)
        first = timed(desk.read)
        again = timed(desk.read)
        ticked = timed(tick_all)
        return recorded * 1e3, first * 1e3, again * 1e3, ticked / ticks * 1e3

    recorded, first, again, ticked = best_of(run, repeats)
    label = f"{books} books, {symbols} symbols"
    return [
        (f"record {trades} trades ({label})", recorded, "ms"),
        ("first read of 3 values on every book", first, "ms"),
        ("re-read, nothing changed", again, "ms"),
        ("price tick, then 3 values on every book", ticked, "ms"),
    ]


def run_all(quick: bool) -> List[Tuple[str, float, str]]:
    if quick:
        calls, objects, fan, rounds, repeats = 2000, 300, 100, 3, 1
        desk = (4, 20, 300, 5)
    else:
        calls, objects, fan, rounds, repeats = 200000, 20000, 2000, 20, 5
        desk = (20, 250, 20000, 50)
    results: List[Tuple[str, float, str]] = []
    results += bench_reads(calls, repeats)
    results += bench_objects(objects, repeats)
    results += bench_fan_out(fan, rounds, repeats)
    results += bench_desk(*desk, repeats=min(repeats, 3))
    dag.reset()
    return results


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="small sizes, for a smoke test")
    parser.add_argument("--json", metavar="PATH", help="also write results to this file")
    args = parser.parse_args(argv)

    env = environment()
    print("dag core benchmark" + (" (quick: sizes too small to compare)" if args.quick else ""))
    for key, value in env.items():
        print(f"  {key}: {value}")
    print()

    results = run_all(args.quick)
    for name, value, unit in results:
        print(f"  {name:<52} {value:10.3f} {unit}")

    if args.json:
        with open(args.json, "w") as out:
            json.dump(
                {
                    "environment": env,
                    "quick": args.quick,
                    "results": [
                        {"name": name, "value": round(value, 4), "unit": unit}
                        for name, value, unit in results
                    ],
                },
                out,
                indent=2,
            )
            out.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
