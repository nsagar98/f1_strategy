import numpy as np
import pandas as pd

from .tyre_model import TyrePerformanceModel
from .strategy import RaceConfig, RaceStrategy


class RaceSimulator:

    def __init__(self, model_type="xgboost", model=None):

        self.model = (
            model if model is not None
            else TyrePerformanceModel(model_type=model_type)
        )

    def simulate(
        self,
        config: RaceConfig,
        strategy: RaceStrategy
    ):

        strategy.validate(config.total_laps)

        records = []

        lap_number = 1
        cumulative_time = 0.0

        for stint_number, stint in enumerate(
            strategy.stints,
            start=1
        ):

            for stint_lap in range(1, stint.laps + 1):

                tyre_age = (
                    stint.initial_tyre_age + stint_lap
                )

                inputs = {
                    "lap_number": lap_number,
                    "tyre_age": tyre_age,
                    "compound": stint.compound,
                    "air_temperature": config.air_temperature,
                    "track_temperature": config.track_temperature,
                    "humidity": config.humidity,
                    "wind_speed": config.wind_speed,
                    "name_acronym": config.driver,
                    "team_name": config.team,
                    "circuit": config.circuit
                }

                prediction = self.model.predict(inputs)

                predicted_pace = prediction[
                    "predicted_lap_time"
                ]

                if not np.isfinite(predicted_pace):
                    raise ValueError("Invalid model prediction")

                is_pit_lap = (
                    stint_lap == stint.laps
                    and stint_number < len(strategy.stints)
                )

                pit_loss = (
                    config.pit_loss if is_pit_lap else 0.0
                )

                lap_time = predicted_pace + pit_loss

                cumulative_time += lap_time

                records.append({
                    "strategy": strategy.name,
                    "lap_number": lap_number,
                    "stint_number": stint_number,
                    "compound": stint.compound,
                    "tyre_age": tyre_age,
                    "predicted_pace": predicted_pace,
                    "is_pit_lap": is_pit_lap,
                    "pit_loss": pit_loss,
                    "lap_time": lap_time,
                    "cumulative_time": cumulative_time,
                    "within_observed_age_range": prediction[
                        "within_observed_age_range"
                    ]
                })

                lap_number += 1

        return pd.DataFrame(records)

    def summarize(self, simulation):

        return {
            "strategy": simulation["strategy"].iloc[0],
            "total_laps": len(simulation),
            "total_race_time": simulation["lap_time"].sum(),
            "average_pace": simulation["predicted_pace"].mean(),
            "pit_stops": int(simulation["is_pit_lap"].sum()),
            "total_pit_loss": simulation["pit_loss"].sum(),
            "unsupported_laps": int(
                (~simulation["within_observed_age_range"]).sum()
            )
        }

    def compare(self, config, strategies):

        summaries = []

        for strategy in strategies:

            simulation = self.simulate(config, strategy)

            summaries.append(
                self.summarize(simulation)
            )

        results = pd.DataFrame(summaries)

        results = results.sort_values(
            "total_race_time"
        ).reset_index(drop=True)

        results["gap_to_fastest"] = (
            results["total_race_time"]
            - results["total_race_time"].min()
        )

        return results

class MonteCarloSimulator:

    def __init__(self, simulator=None):

        self.simulator = (
            simulator if simulator is not None
            else RaceSimulator()
        )

    def simulate(
        self,
        config,
        strategy,
        iterations=1000,
        lap_sigma=0.5,
        race_sigma=0.2,
        pit_sigma=1.0,
        seed=42
    ):

        if iterations <= 0:
            raise ValueError("Iterations must be positive")

        if min(lap_sigma, race_sigma, pit_sigma) < 0:
            raise ValueError("Sigma cannot be negative")

        rng = np.random.default_rng(seed)

        baseline = self.simulator.simulate(
            config,
            strategy
        )

        predicted_pace = baseline[
            "predicted_pace"
        ].to_numpy()

        n_laps = len(predicted_pace)

        lap_noise = rng.normal(
            0,
            lap_sigma,
            size=(iterations, n_laps)
        )

        race_noise = rng.normal(
            0,
            race_sigma,
            size=(iterations, 1)
        )

        simulated_laps = np.maximum(
            predicted_pace + lap_noise + race_noise,
            1.0
        )

        pit_losses = rng.normal(
            config.pit_loss,
            pit_sigma,
            size=(iterations, strategy.pit_stops)
        )

        pit_losses = np.maximum(
            pit_losses,
            0
        )

        total_times = (
            simulated_laps.sum(axis=1)
            + pit_losses.sum(axis=1)
        )

        return pd.DataFrame({
            "iteration": np.arange(1, iterations + 1),
            "strategy": strategy.name,
            "total_race_time": total_times
        })

    def summarize(self, results):

        times = results["total_race_time"]

        return {
            "strategy": results["strategy"].iloc[0],
            "mean_time": times.mean(),
            "median_time": times.median(),
            "std_time": times.std(),
            "p05": times.quantile(0.05),
            "p95": times.quantile(0.95),
            "minimum_time": times.min(),
            "maximum_time": times.max()
        }