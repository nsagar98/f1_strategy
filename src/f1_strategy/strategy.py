from dataclasses import dataclass


@dataclass(frozen=True)
class Stint:

    compound: str
    laps: int
    initial_tyre_age: int = 0

    def __post_init__(self):

        if self.compound not in ["SOFT", "MEDIUM", "HARD"]:
            raise ValueError("Invalid tyre compound")

        if self.laps <= 0:
            raise ValueError("Stint must contain at least one lap")

        if self.initial_tyre_age < 0:
            raise ValueError("Tyre age cannot be negative")


@dataclass(frozen=True)
class RaceStrategy:

    name: str
    stints: tuple[Stint, ...]

    @property
    def total_laps(self):

        return sum(stint.laps for stint in self.stints)

    @property
    def pit_stops(self):

        return max(0, len(self.stints) - 1)

    @property
    def pit_laps(self):

        laps = []
        cumulative = 0

        for stint in self.stints[:-1]:

            cumulative += stint.laps
            laps.append(cumulative)

        return laps

    def validate(self, race_laps):

        if not self.stints:
            raise ValueError("Strategy must contain stints")

        if self.total_laps != race_laps:
            raise ValueError(
                f"Strategy contains {self.total_laps} laps, "
                f"but race requires {race_laps}"
            )

        compounds = {
            stint.compound for stint in self.stints
        }

        if len(compounds) < 2:
            raise ValueError(
                "Dry race strategy requires two compounds"
            )


@dataclass(frozen=True)
class RaceConfig:

    circuit: str
    driver: str
    team: str
    total_laps: int

    air_temperature: float
    track_temperature: float
    humidity: float
    wind_speed: float

    pit_loss: float = 22.0