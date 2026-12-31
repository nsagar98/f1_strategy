from types import SimpleNamespace

import pandas as pd
import pytest

from f1_strategy.optimizer import StrategyOptimizer


@pytest.fixture
def optimizer():
    return StrategyOptimizer(simulator=None)


@pytest.fixture
def strategies(optimizer):

    return optimizer.generate_strategies(
        total_laps=57,
        pit_stops=(1, 2),
        min_stint=5,
        lap_step=3
    )


def test_candidates_generated(strategies):
    assert len(strategies) > 0


def test_total_laps(strategies):

    assert all(
        strategy.total_laps == 57
        for strategy in strategies
    )


def test_minimum_stint(strategies):

    assert all(
        stint.laps >= 5
        for strategy in strategies
        for stint in strategy.stints
    )


def test_compound_rule(strategies):

    assert all(
        len({
            stint.compound
            for stint in strategy.stints
        }) >= 2
        for strategy in strategies
    )


def test_pit_stop_count(strategies):

    assert all(
        strategy.pit_stops in (1, 2)
        for strategy in strategies
    )


def test_unique_strategies(strategies):

    names = [
        strategy.name
        for strategy in strategies
    ]

    assert len(names) == len(set(names))


def test_valid_pit_laps(strategies):

    assert all(
        0 < lap < 57
        for strategy in strategies
        for lap in strategy.pit_laps
    )


def test_invalid_step(optimizer):

    with pytest.raises(ValueError):

        optimizer.generate_strategies(
            total_laps=57,
            lap_step=0
        )


def test_candidate_count(strategies):
    one_stop = sum(
        s.pit_stops == 1 for s in strategies
    )

    two_stop = sum(
        s.pit_stops == 2 for s in strategies
    )

    assert one_stop == 96
    assert two_stop == 2520
    assert len(strategies) == 2616


def test_optimization_ranking():

    class MockSimulator:

        def simulate(self, config, strategy):

            return pd.DataFrame({
                "lap_time": [
                    100 + strategy.pit_stops
                ]
            })

        def summarize(self, simulation):

            return {
                "total_race_time":
                    simulation["lap_time"].sum(),
                "unsupported_laps": 0
            }

    optimizer = StrategyOptimizer(
        simulator=MockSimulator()
    )

    strategies = optimizer.generate_strategies(
        total_laps=20,
        pit_stops=(1, 2),
        min_stint=5,
        lap_step=5
    )

    results, elapsed = optimizer.optimize(
        SimpleNamespace(total_laps=20),
        strategies
    )

    assert results[
        "total_race_time"
    ].is_monotonic_increasing

    assert results.iloc[0]["rank"] == 1

    assert results.iloc[0]["gap_to_fastest"] == 0

    assert elapsed >= 0