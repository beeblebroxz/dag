"""
Leaving a scenario puts back the results it displaced (review 2026-11-09,
performance 4).

An override discards the cached results of everything downstream of it, and
so does reverting it. The results from before the scenario are kept while it
runs and put back when it exits, unless something underneath changed in the
meantime. These tests cover both halves: that the base results come back
without being recomputed, and that they do not come back when they would be
wrong.
"""

import gc
import random

import pytest

import dag
from dag.core import DagManager


class Counted(dag.Model):
    """X -> Slow -> Top, counting evaluations of Slow and Top."""

    @dag.computed(dag.Input)
    def Log(self):
        return []

    @dag.computed(dag.Input | dag.Overridable)
    def X(self):
        return 1.0

    @dag.computed(dag.Input | dag.Overridable)
    def Y(self):
        return 10.0

    @dag.computed
    def Slow(self):
        dag.untracked(lambda: self.Log()).append('Slow')
        return self.X() * 2

    @dag.computed
    def Top(self):
        dag.untracked(lambda: self.Log()).append('Top')
        return self.Slow() + self.Y()


class TestBaseResultsComeBack:

    def setup_method(self):
        dag.reset()

    def test_the_reviews_example(self):
        m = Counted()
        log = m.Log()
        assert m.Slow() == 2.0
        with dag.scenario():
            m.X.override(5.0)
            assert m.Slow() == 10.0
        assert m.Slow() == 2.0
        assert log == ['Slow', 'Slow']  # once at base, once under the override

    def test_results_not_read_inside_the_scenario_come_back_too(self):
        m = Counted()
        log = m.Log()
        assert m.Top() == 12.0
        with dag.scenario():
            m.X.override(5.0)
        assert m.Top() == 12.0
        assert log == ['Top', 'Slow']

    def test_many_scenarios_cost_one_base_valuation(self):
        m = Counted()
        log = m.Log()
        assert m.Top() == 12.0
        for bump in range(1, 11):
            with dag.scenario():
                m.X.override(1.0 + bump)
                assert m.Top() == (1.0 + bump) * 2 + 10.0
        assert m.Top() == 12.0
        assert log.count('Slow') == 11
        assert log.count('Top') == 11

    def test_nested_scenarios_put_back_each_level(self):
        m = Counted()
        log = m.Log()
        assert m.Top() == 12.0
        with dag.scenario():
            m.X.override(5.0)
            assert m.Top() == 20.0
            with dag.scenario():
                m.Y.override(0.0)
                assert m.Top() == 10.0
            assert m.Top() == 20.0
            assert log.count('Top') == 3  # the outer scenario's result came back
        assert m.Top() == 12.0
        assert log.count('Top') == 3
        assert log.count('Slow') == 2

    def test_the_overridden_cells_own_result_comes_back(self):
        calls = []

        class Model(dag.Model):
            @dag.computed(dag.Input)
            def Quote(self):
                return 10.0

            @dag.computed(dag.Overridable)
            def Spot(self):
                calls.append('Spot')
                return self.Quote() + 1

            @dag.computed
            def Price(self):
                return self.Spot() * 2

        m = Model()
        assert m.Price() == 22.0
        with dag.scenario():
            m.Spot.override(0.0)
            assert m.Price() == 0.0
        assert m.Spot() == 11.0
        assert calls == ['Spot']

        # And it still hears about its own inputs.
        m.Quote.set(20.0)
        assert m.Price() == 42.0

    def test_a_result_above_a_cached_error_comes_back(self):
        """Safe caught Ratio's error and cached a fallback. A node in ERROR
        is retried on every read, so it is Safe that shows whether the
        results came back."""
        calls = []

        class Model(dag.Model):
            @dag.computed(dag.Input)
            def Denominator(self):
                return 0

            @dag.computed(dag.Overridable)
            def Scale(self):
                return 1

            @dag.computed
            def Ratio(self):
                return 10 * self.Scale() / self.Denominator()

            @dag.computed
            def Safe(self):
                calls.append('Safe')
                try:
                    return self.Ratio()
                except Exception:
                    return 'n/a'

        m = Model()
        assert m.Safe() == 'n/a'
        with dag.scenario():
            m.Scale.override(2)
            assert m.Safe() == 'n/a'
        assert m.Safe() == 'n/a'
        assert calls == ['Safe', 'Safe']

        # Back above the error, it still hears when the error may clear.
        m.Denominator.set(5)
        assert m.Safe() == 2.0

    def test_three_greeks_do_not_evict_each_other(self):
        """The case reported from lattice: each cell bumps and reprices in
        its own scenario, and used to discard the other two."""
        valuations = []

        class Option(dag.Model):
            @dag.computed(dag.Input | dag.Overridable)
            def Spot(self):
                return 100.0

            @dag.computed(dag.Input | dag.Overridable)
            def Vol(self):
                return 0.2

            @dag.computed
            def Price(self):
                valuations.append(1)
                return self.Spot() ** 2 * self.Vol()

            @dag.computed
            def Delta(self):
                with dag.scenario():
                    self.Spot.override(self.Spot() + 1.0)
                    up = self.Price()
                return up - self.Price()

            @dag.computed
            def Gamma(self):
                spot = self.Spot()
                with dag.scenario():
                    self.Spot.override(spot + 1.0)
                    up = self.Price()
                with dag.scenario():
                    self.Spot.override(spot - 1.0)
                    down = self.Price()
                return up - 2 * self.Price() + down

            @dag.computed
            def Vega(self):
                with dag.scenario():
                    self.Vol.override(self.Vol() + 0.01)
                    up = self.Price()
                return up - self.Price()

        option = Option()
        greeks = (option.Delta(), option.Gamma(), option.Vega())
        assert len(valuations) == 5  # base, and one per bump

        assert (option.Delta(), option.Gamma(), option.Vega()) == greeks
        assert option.Price() == 100.0 ** 2 * 0.2
        assert len(valuations) == 5

        # Each of them still hears about a real change.
        option.Vol.set(0.3)
        assert option.Delta() == pytest.approx((101.0 ** 2 - 100.0 ** 2) * 0.3)
        assert option.Vega() == pytest.approx(100.0 ** 2 * 0.01)
        assert option.Gamma() == pytest.approx(2 * 0.3)

    def test_apply_overrides_puts_results_back(self):
        m = Counted()
        log = m.Log()
        assert m.Top() == 12.0

        overrides = dag.OverrideSet()
        overrides.add(m, 'X', 5.0)
        ctx = dag.apply_overrides(overrides)
        assert m.Top() == 12.0  # in effect only inside the block

        with ctx:
            assert m.Top() == 20.0
        assert m.Top() == 12.0
        assert log.count('Top') == 2

    def test_branch_puts_results_back(self):
        m = Counted()
        log = m.Log()
        assert m.Top() == 12.0
        with dag.branch() as b:
            m.X.override(5.0)
            assert m.Top() == 20.0
        assert m.Top() == 12.0
        with b:
            assert m.Top() == 20.0
        assert m.Top() == 12.0
        assert log.count('Top') == 3

    @pytest.mark.python_core
    def test_nothing_is_left_behind(self):
        m = Counted()
        m.Top()
        with dag.scenario() as ctx:
            m.X.override(5.0)
            m.Top()
            assert ctx._stash
        manager = DagManager.get_instance()
        assert ctx._stash == {}
        assert manager._stash_layers == []
        assert manager._walks == []


class TestStaleResultsDoNotComeBack:

    def setup_method(self):
        dag.reset()

    def test_input_set_inside_the_scenario(self):
        m = Counted()
        assert m.Top() == 12.0
        with dag.scenario():
            m.X.override(5.0)
            m.Y.set(100.0)
            assert m.Top() == 110.0
        assert m.Top() == 102.0

    def test_input_set_inside_the_scenario_without_reading(self):
        m = Counted()
        assert m.Top() == 12.0
        with dag.scenario():
            m.X.override(5.0)
            m.Y.set(100.0)
        assert m.Top() == 102.0

    def test_overridden_input_set_inside_the_scenario(self):
        m = Counted()
        assert m.Top() == 12.0
        with dag.scenario():
            m.X.override(5.0)
            m.X.set(3.0)
            assert m.Top() == 20.0  # the override still wins
        assert m.Top() == 16.0

    def test_change_several_levels_below_a_stashed_result(self):
        class Model(dag.Model):
            @dag.computed(dag.Input)
            def Quote(self):
                return 1.0

            @dag.computed(dag.Overridable)
            def Spot(self):
                return 100.0

            @dag.computed
            def Rate(self):
                return self.Quote() * 2

            @dag.computed
            def Forward(self):
                return self.Spot() + self.Rate()

            @dag.computed
            def Price(self):
                return self.Forward() * 10

        m = Model()
        assert m.Price() == 1020.0
        with dag.scenario():
            m.Spot.override(0.0)
            m.Quote.set(2.0)  # reaches Price only through cells that are INVALID
        assert m.Price() == 1040.0

    def test_input_read_only_outside_the_scenario(self):
        """Under the override Price stops reading OtherVol. A change to
        OtherVol inside the scenario must still cancel the base result."""

        class Model(dag.Model):
            @dag.computed(dag.Overridable)
            def Spot(self):
                return 100.0

            @dag.computed(dag.Input)
            def Vol(self):
                return 2

            @dag.computed(dag.Input)
            def OtherVol(self):
                return 7

            @dag.computed
            def Price(self):
                if self.Spot() > 100.5:
                    return self.Spot() * self.Vol()
                return self.Spot() * self.OtherVol()

        m = Model()
        assert m.Price() == 700.0
        with dag.scenario():
            m.Spot.override(101.0)
            assert m.Price() == 202.0
            m.OtherVol.set(8)
            assert m.Price() == 202.0
        assert m.Price() == 800.0

        # The base result is back above its base inputs only: Vol is no
        # longer one of them.
        with dag.scenario():
            m.Spot.override(101.0)
            assert m.Price() == 202.0
        node = m.Price._node
        assert {key.method_name for key in node.inputs} == {'Spot', 'OtherVol'}

    def test_clear_value_and_invalidate_inside_the_scenario(self):
        m = Counted()
        log = m.Log()
        m.Y.set(50.0)
        assert m.Top() == 52.0
        with dag.scenario():
            m.X.override(5.0)
            m.Y.clearValue()
        assert m.Top() == 12.0

        with dag.scenario():
            m.X.override(5.0)
            m.Slow.invalidate()
        before = log.count('Slow')
        assert m.Top() == 12.0
        assert log.count('Slow') == before + 1  # recomputed, as asked

    def test_result_first_computed_inside_the_scenario(self):
        m = Counted()
        with dag.scenario():
            m.X.override(5.0)
            assert m.Top() == 20.0
            m.Y.override(0.0)  # discards a result that is not a base result
            assert m.Top() == 10.0
        assert m.Top() == 12.0

    def test_result_computed_between_two_overrides(self):
        """Mid is recomputed under the first override, then discarded by the
        second. Uses read it, so Uses must not come back above it."""

        class Model(dag.Model):
            @dag.computed(dag.Overridable)
            def A(self):
                return 1

            @dag.computed(dag.Overridable)
            def B(self):
                return 2

            @dag.computed
            def Sum(self):
                return self.A() + self.B()

            @dag.computed
            def Uses(self):
                return self.Sum() * 2

        m = Model()
        with dag.scenario():
            m.B.override(3)
            with dag.scenario():
                assert m.Uses() == 8
                m.A.override(0)
            # Uses came back to what it was in the outer scenario.
            assert m.Uses() == 8
        assert m.Uses() == 6

    def test_object_released_inside_the_scenario(self):
        class Market(dag.Model):
            @dag.computed(dag.Input)
            def Spot(self):
                return 100.0

        class Holder(dag.Model):
            @dag.computed(dag.Input)
            def Market(self):
                return None

            @dag.computed(dag.Overridable)
            def Scale(self):
                return 1

            @dag.computed
            def Value(self):
                return self.Market().Spot() * self.Scale()

        holder = Holder()
        holder.Market.set(Market())
        assert holder.Value() == 100.0
        with dag.scenario():
            holder.Scale.override(2)
            replacement = Market()
            replacement.Spot.set(50.0)
            holder.Market.set(replacement)
            gc.collect()
        assert holder.Value() == 50.0

    def test_scenarios_exited_out_of_order(self):
        m = Counted()
        assert m.Top() == 12.0
        outer, inner = dag.scenario(), dag.scenario()
        outer.__enter__()
        m.X.override(5.0)
        inner.__enter__()
        m.Y.override(0.0)
        assert m.Top() == 10.0
        outer.__exit__(None, None, None)
        assert m.Top() == 2.0   # only Y is still overridden
        inner.__exit__(None, None, None)
        assert m.Top() == 12.0

    @pytest.mark.python_core
    def test_change_already_under_way_on_another_thread(self):
        """A set() that started before the scenario was entered does not
        know to cancel stashed results, so nothing is stashed while it is
        still walking. Simulated by registering such a walk by hand."""
        m = Counted()
        log = m.Log()
        assert m.Top() == 12.0
        manager = DagManager.get_instance()
        manager._walks.append(None)
        try:
            with dag.scenario():
                m.X.override(5.0)
        finally:
            manager._walks.pop()
        assert m.Top() == 12.0
        assert log.count('Top') == 2  # recomputed rather than put back

    def test_watchers_are_still_notified(self):
        m = Counted()
        seen = []

        def on_change(node):
            seen.append(node.method_name)

        assert m.Top() == 12.0
        m.Top.watch(on_change)
        with dag.scenario():
            m.X.override(5.0)
            dag.flush()
            assert seen == ['Top']
            assert m.Top() == 20.0
        dag.flush()
        assert seen == ['Top', 'Top']

        # Top is VALID again after the scenario, so the next change notifies
        # without the callback having to re-read it.
        m.X.set(3.0)
        dag.flush()
        assert seen == ['Top', 'Top', 'Top']


# --- Randomized comparison against a plain recomputation -------------------

DEFAULTS = {'A': 1, 'B': 2, 'C': 5, 'Flag': 1, 'X': 7}
INPUTS = tuple(DEFAULTS)
CELLS = ('Sum', 'Pick', 'Prod', 'Safe', 'Mid', 'Uses', 'BumpA', 'Delta',
         'Nested', 'Cross', 'Scaled', 'Top')


class Peer(dag.Model):
    @dag.computed(dag.Input | dag.Overridable)
    def X(self):
        return 7

    @dag.computed
    def Twice(self):
        return self.X() * 2


class Graph(dag.Model):
    """A small graph with one of everything: a conditional dependency, a
    cell that catches a dependency's error, an overridable computed cell,
    cells that bump and reprice in their own scenarios (one inside another),
    a cross-object dependency and a parameterized cell."""

    @dag.computed(dag.Input)
    def Peer(self):
        return None

    @dag.computed(dag.Input | dag.Overridable)
    def A(self):
        return 1

    @dag.computed(dag.Input | dag.Overridable)
    def B(self):
        return 2

    @dag.computed(dag.Input | dag.Overridable)
    def C(self):
        return 5

    @dag.computed(dag.Input | dag.Overridable)
    def Flag(self):
        return 1

    @dag.computed
    def Sum(self):
        return self.A() + self.B()

    @dag.computed
    def Pick(self):
        return self.B() if self.Flag() else self.C()

    @dag.computed
    def Prod(self):
        return self.Sum() * self.Pick()

    @dag.computed
    def Ratio(self):
        return 12 // (self.A() - 3)

    @dag.computed
    def Safe(self):
        try:
            return self.Ratio()
        except Exception:
            return -1

    @dag.computed(dag.Overridable)
    def Mid(self):
        return self.Sum() + self.C()

    @dag.computed
    def Uses(self):
        return self.Mid() * 2

    @dag.computed
    def BumpA(self):
        with dag.scenario():
            self.A.override(self.A() + 1)
            return self.Prod()

    @dag.computed
    def Delta(self):
        return self.BumpA() - self.Prod()

    @dag.computed
    def Nested(self):
        base = self.Pick()
        with dag.scenario():
            self.C.override(self.C() + 10)
            return self.Delta() + self.Pick() + self.Uses() - base

    @dag.computed
    def Cross(self):
        return self.Peer().Twice() + self.A()

    @dag.computed
    def Scaled(self, n):
        return self.Sum() * n

    @dag.computed
    def Top(self):
        return (
            self.Delta() + self.Safe() + self.Nested() + self.Cross() + self.Scaled(3)
        )


def expected(env):
    """Every cell of Graph, computed plainly from the inputs in effect."""

    def cells(e):
        out = {}
        out['Sum'] = e['A'] + e['B']
        out['Pick'] = e['B'] if e['Flag'] else e['C']
        out['Prod'] = out['Sum'] * out['Pick']
        out['Safe'] = 12 // (e['A'] - 3) if e['A'] != 3 else -1
        out['Mid'] = e['Mid'] if 'Mid' in e else out['Sum'] + e['C']
        out['Uses'] = out['Mid'] * 2
        return out

    out = cells(env)
    bumped = cells(dict(env, A=env['A'] + 1))
    out['BumpA'] = bumped['Prod']
    out['Delta'] = bumped['Prod'] - out['Prod']
    env_c = dict(env, C=env['C'] + 10)
    in_c = cells(env_c)
    bumped_c = cells(dict(env_c, A=env_c['A'] + 1))
    out['Nested'] = (
        (bumped_c['Prod'] - in_c['Prod']) + in_c['Pick'] + in_c['Uses'] - out['Pick']
    )
    out['Cross'] = env['X'] * 2 + env['A']
    out['Scaled'] = out['Sum'] * 3
    out['Top'] = out['Delta'] + out['Safe'] + out['Nested'] + out['Cross'] + out['Scaled']
    return out


def run_random_session(seed, steps=200):
    """Apply random sets, overrides, scenario entries and exits, and check
    every value read against ``expected``."""
    rng = random.Random(seed)
    dag.reset()
    holder = {'peer': Peer()}
    m = Graph()
    m.Peer.set(holder['peer'])
    base = dict(DEFAULTS)
    layers = []      # the overrides of each entered scenario, outermost first
    scenarios = []
    log = []

    def in_effect():
        env = dict(base)
        for layer in layers:
            env.update(layer)
        return env

    def accessor(name):
        return holder['peer'].X if name == 'X' else getattr(m, name)

    def check(name):
        want = expected(in_effect())[name]
        got = m.Scaled(3) if name == 'Scaled' else getattr(m, name)()
        assert got == want, 'seed %d, %s after:\n%s' % (seed, name, '\n'.join(log[-30:]))

    for _ in range(steps):
        op = rng.random()
        if op < 0.40:
            name = rng.choice(CELLS)
            log.append('read %s' % name)
            check(name)
        elif op < 0.55:
            name, value = rng.choice(INPUTS), rng.randrange(0, 6)
            log.append('set %s=%d' % (name, value))
            accessor(name).set(value)
            base[name] = value
        elif op < 0.60:
            name = rng.choice(INPUTS)
            log.append('clear %s' % name)
            accessor(name).clearValue()
            base[name] = DEFAULTS[name]
        elif op < 0.72 and len(scenarios) < 3:
            log.append('enter')
            scenarios.append(dag.scenario())
            scenarios[-1].__enter__()
            layers.append({})
        elif op < 0.87 and scenarios:
            name, value = rng.choice(INPUTS + ('Mid',)), rng.randrange(0, 6)
            log.append('override %s=%d' % (name, value))
            accessor(name).override(value)
            layers[-1][name] = value
        elif op < 0.96 and scenarios:
            log.append('exit')
            scenarios.pop().__exit__(None, None, None)
            layers.pop()
        elif op < 0.975 and len(scenarios) < 3:
            name, value = rng.choice(INPUTS + ('Mid',)), rng.randrange(0, 6)
            log.append('apply_overrides %s=%d' % (name, value))
            overrides = dag.OverrideSet()
            overrides.add(holder['peer'] if name == 'X' else m, name, value)
            scenarios.append(dag.apply_overrides(overrides))
            scenarios[-1].__enter__()
            layers.append({name: value})
        elif op < 0.98 and not any('X' in layer for layer in layers):
            log.append('replace the peer object')
            holder['peer'] = Peer()
            holder['peer'].X.set(base['X'])
            m.Peer.set(holder['peer'])
        elif op < 0.99:
            name = rng.choice(CELLS[:6])
            log.append('invalidate %s' % name)
            getattr(m, name).invalidate()
        else:
            log.append('flush')
            dag.flush()

        if seed % 2 and rng.random() < 0.1:
            for name in CELLS:
                check(name)

    while scenarios:
        scenarios.pop().__exit__(None, None, None)
        layers.pop()
    for name in CELLS:
        check(name)


class TestAgainstPlainRecomputation:

    @pytest.mark.parametrize('seed', range(150))
    def test_random_session(self, seed):
        run_random_session(seed)

    @pytest.mark.python_core
    def test_the_sessions_do_put_results_back(self):
        """Guard against the comparison passing only because nothing is ever
        restored."""
        dag.reset()
        manager = DagManager.get_instance()
        restored = []
        original = manager._restore_stashed

        def counting(key, stash, done):
            before = len(done)
            original(key, stash, done)
            restored.append(len(done) - before)

        manager._restore_stashed = counting
        try:
            for seed in range(20):
                run_random_session(seed)
                # dag.reset() re-initialises the manager in place.
                manager._restore_stashed = counting
        finally:
            del manager._restore_stashed
        assert sum(restored) > 200


# --- Inputs chosen by a value, with nested and on-graph scenarios -----------

RING = 6


class Ring(dag.Model):
    """Cells whose inputs are picked by another cell's value, so that a
    result recomputed inside a scenario can read different inputs from the
    one it replaced. ``Bumped`` reprices in a scenario of its own."""

    @dag.computed(dag.Input | dag.Overridable)
    def A(self, i):
        return 1.0

    @dag.computed(dag.Overridable)
    def Sel(self):
        return int(self.A(0)) % RING

    @dag.computed
    def B(self, i):
        value = self.A(i) + self.A((i + self.Sel()) % RING)
        if value > 14:
            raise ValueError('big')
        return value

    @dag.computed(dag.Overridable)
    def C(self, i):
        try:
            return self.B(i) * 2 + self.B((i + 1) % RING)
        except Exception:
            return -1.0

    @dag.computed
    def Bumped(self, i):
        base = self.C(i)
        with dag.scenario():
            self.A.override(self.A(i) + 1, i)
            up = self.C(i)
        return up - base

    @dag.computed
    def Total(self):
        return sum(self.C(i) for i in range(RING)) + self.Bumped(0)


def ring_expected(a, sel_override, c_overrides):
    """C, Bumped and Total of a Ring, computed without dag."""

    def b(values, i):
        sel = sel_override if sel_override is not None else int(values[0]) % RING
        value = values[i] + values[(i + sel) % RING]
        if value > 14:
            raise ValueError('big')
        return value

    def c(values, i):
        if i in c_overrides:
            return c_overrides[i]
        try:
            return b(values, i) * 2 + b(values, (i + 1) % RING)
        except ValueError:
            return -1.0

    def bumped(i):
        up = list(a)
        up[i] += 1
        return c(up, i) - c(a, i)

    def total():
        return sum(c(a, i) for i in range(RING)) + bumped(0)

    return (lambda i: c(a, i)), bumped, total


def run_ring_session(seed, steps=25):
    """Random sets, clears, invalidations and nested scenarios on a Ring,
    comparing every value read with ``ring_expected``."""
    rng = random.Random(seed)
    dag.reset()
    m = Ring()
    base = [1.0] * RING
    layers = []

    def check():
        a = list(base)
        sel_override = None
        c_overrides = {}
        for layer in layers:
            for i, value in layer['A'].items():
                a[i] = value
            if layer['Sel'] is not None:
                sel_override = layer['Sel']
            c_overrides.update(layer['C'])
        c, bumped, total = ring_expected(a, sel_override, c_overrides)
        what = rng.choice(['C', 'Bumped', 'Total', 'all'])
        if what in ('C', 'all'):
            for i in rng.sample(range(RING), 3):
                assert m.C(i) == c(i), (seed, 'C', i)
        if what in ('Bumped', 'all'):
            i = rng.randrange(RING)
            assert m.Bumped(i) == bumped(i), (seed, 'Bumped', i)
        if what in ('Total', 'all'):
            assert m.Total() == total(), (seed, 'Total')

    def body(depth):
        for _ in range(rng.randint(1, 6)):
            op = rng.random()
            if op < 0.3:
                check()
            elif op < 0.5:
                i, value = rng.randrange(RING), float(rng.randint(0, 9))
                m.A.set(value, i)
                base[i] = value
            elif op < 0.55:
                i = rng.randrange(RING)
                m.A.clearValue(i)
                base[i] = 1.0
            elif op < 0.6:
                m.C.invalidate(rng.randrange(RING))
            elif depth < 3:
                layer = {'A': {}, 'Sel': None, 'C': {}}
                layers.append(layer)
                with dag.scenario():
                    for _ in range(rng.randint(1, 3)):
                        kind = rng.random()
                        if kind < 0.6:
                            i, value = rng.randrange(RING), float(rng.randint(0, 9))
                            m.A.override(value, i)
                            layer['A'][i] = value
                        elif kind < 0.8:
                            value = rng.randrange(RING)
                            m.Sel.override(value)
                            layer['Sel'] = value
                        else:
                            i, value = rng.randrange(RING), float(rng.randint(-5, 5))
                            m.C.override(value, i)
                            layer['C'][i] = value
                        if rng.random() < 0.5:
                            check()
                    body(depth + 1)
                layers.pop()
                check()

    for _ in range(steps):
        body(0)
    check()


class TestInputsChosenByAValue:
    """A result kept by a scenario must not come back once something it was
    computed from has changed, even if the cell in between was recomputed
    along a different path and no longer leads to what changed."""

    def setup_method(self):
        dag.reset()

    def test_set_below_a_cell_recomputed_with_other_inputs(self):
        # C(5) reads B(0), which reads A(3) while Sel is 3. The outer
        # scenario keeps C(5). Inside, Sel becomes 0, B(0) is recomputed
        # without A(3), and A(3) is then set: the walk from A(3) no longer
        # reaches B(0) or C(5).
        m = Ring()
        m.A.set(3.0, 0)
        m.C(5)
        with dag.scenario():
            m.A.override(6.0, 5)
            with dag.scenario():
                m.A.override(8.0, 5)
                m.Total()
                m.A.override(0.0, 0)
                m.C(0)
                m.A.set(6.0, 3)
            m.C(0)
        got = [m.C(i) for i in range(RING)], m.Total()

        dag.reset()
        fresh = Ring()
        fresh.A.set(3.0, 0)
        fresh.A.set(6.0, 3)
        assert got == ([fresh.C(i) for i in range(RING)], fresh.Total())

    def test_set_below_a_cell_an_inner_scenario_left_without_a_result(self):
        # The order in which a walk visits a node's dependents follows the
        # objects' addresses, so the failure this guards against showed up
        # only for some instances. Hence the repeats.
        for _ in range(40):
            dag.reset()
            m = Ring()
            m.A.set(8.0, 0)
            m.Bumped(4)
            m.C(3)
            with dag.scenario():
                m.A.override(8.0, 3)
                m.C(5)
                m.Total()
                m.A.set(2.0, 4)
                m.C(3)
            assert m.C(3) == 14.0

    @pytest.mark.parametrize('seed', range(40))
    def test_random_session(self, seed):
        run_ring_session(seed)
