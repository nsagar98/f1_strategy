from itertools import product, combinations
from time import perf_counter

import numpy as np
import pandas as pd

from f1_strategy.strategy import Stint, RaceStrategy


class StrategyOptimizer:

    def __init__(self, simulator):
        self.simulator = simulator

    def generate_strategies(
        self,
        total_laps,
        pit_stops=(1, 2),
        compounds=("SOFT", "MEDIUM", "HARD"),
        min_stint=5,
        lap_step=3
    ):

        if total_laps < 1 or min_stint < 1 or lap_step < 1:
            raise ValueError("Invalid search parameters")

        if any(stops < 1 for stops in pit_stops):
            raise ValueError("At least one pit stop required")

        strategies = []

        pit_windows = range(
            min_stint,
            total_laps - min_stint + 1,
            lap_step
        )

        for stops in pit_stops:

            stint_count = stops + 1

            for pit_laps in combinations(
                pit_windows,
                stops
            ):

                boundaries = (
                    0,
                    *pit_laps,
                    total_laps
                )

                lengths = tuple(
                    boundaries[i + 1] - boundaries[i]
                    for i in range(stint_count)
                )

                if min(lengths) < min_stint:
                    continue

                for sequence in product(
                    compounds,
                    repeat=stint_count
                ):

                    if len(set(sequence)) < 2:
                        continue

                    stints = tuple(
                        Stint(compound, laps)
                        for compound, laps
                        in zip(sequence, lengths)
                    )

                    name = " | ".join(
                        f"{compound}-{laps}"
                        for compound, laps
                        in zip(sequence, lengths)
                    )

                    strategy = RaceStrategy(
                        name=name,
                        stints=stints
                    )

                    strategy.validate(total_laps)

                    strategies.append(strategy)

        return strategies

    def optimize(self, config, strategies):

        records = []
        start = perf_counter()

        for strategy in strategies:

            simulation = self.simulator.simulate(
                config,
                strategy
            )

            summary = self.simulator.summarize(
                simulation
            )

            total_time = summary["total_race_time"]

            if not np.isfinite(total_time):
                continue

            records.append({
                "strategy": strategy.name,
                "pit_stops": strategy.pit_stops,
                "pit_laps": tuple(strategy.pit_laps),
                "total_race_time": total_time,
                "unsupported_laps": summary[
                    "unsupported_laps"
                ]
            })

        if not records:
            raise ValueError("No valid simulation results")

        results = pd.DataFrame(records)

        results = results.sort_values(
            "total_race_time"
        ).reset_index(drop=True)

        results["rank"] = results.index + 1

        results["gap_to_fastest"] = (
            results["total_race_time"]
            - results["total_race_time"].iloc[0]
        )

        elapsed = perf_counter() - start

        return results, elapsed