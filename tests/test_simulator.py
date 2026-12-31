import pytest

from f1_strategy.strategy import (
    Stint,
    RaceStrategy,
    RaceConfig
)

from f1_strategy.simulator import RaceSimulator


class MockTyreModel:

    def predict(self, inputs):

        return {
            "predicted_lap_time": 90.0,
            "within_observed_age_range": True
        }


@pytest.fixture
def config():

    return RaceConfig(
        circuit="Sakhir",
        driver="VER",
        team="Red Bull Racing",
        total_laps=57,
        air_temperature=24,
        track_temperature=32,
        humidity=50,
        wind_speed=3,
        pit_loss=22
    )


@pytest.fixture
def strategy():

    return RaceStrategy(
        name="Test Strategy",
        stints=(
            Stint("MEDIUM", 25),
            Stint("HARD", 32)
        )
    )


@pytest.fixture
def simulator():

    return RaceSimulator(
        model=MockTyreModel()
    )


def test_total_laps(config, strategy, simulator):

    result = simulator.simulate(config, strategy)

    assert len(result) == 57


def test_pit_stop_count(config, strategy, simulator):

    result = simulator.simulate(config, strategy)

    assert result["is_pit_lap"].sum() == 1


def test_pit_stop_lap(config, strategy, simulator):

    result = simulator.simulate(config, strategy)

    pit_laps = result.loc[
        result["is_pit_lap"],
        "lap_number"
    ].tolist()

    assert pit_laps == [25]


def test_tyre_age_reset(config, strategy, simulator):

    result = simulator.simulate(config, strategy)

    lap_26 = result[
        result["lap_number"] == 26
    ].iloc[0]

    assert lap_26["tyre_age"] == 1

    assert lap_26["compound"] == "HARD"


def test_total_race_time(config, strategy, simulator):

    result = simulator.simulate(config, strategy)

    expected = 57 * 90 + 22

    assert result["lap_time"].sum() == expected

    assert result["cumulative_time"].iloc[-1] == expected


def test_invalid_strategy(config, simulator):

    invalid = RaceStrategy(
        name="Invalid",
        stints=(
            Stint("SOFT", 15),
            Stint("HARD", 20)
        )
    )

    with pytest.raises(ValueError):

        simulator.simulate(config, invalid)


def test_single_compound(config, simulator):

    invalid = RaceStrategy(
        name="Invalid Compound Strategy",
        stints=(
            Stint("SOFT", 25),
            Stint("SOFT", 32)
        )
    )

    with pytest.raises(ValueError):

        simulator.simulate(config, invalid)


def test_invalid_compound():

    with pytest.raises(ValueError):

        Stint("INVALID", 20)


def test_invalid_stint_length():

    with pytest.raises(ValueError):

        Stint("SOFT", 0)