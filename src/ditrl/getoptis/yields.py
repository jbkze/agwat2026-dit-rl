"""Yield models for GET-OPTIS: AquaCrop-OSPy itself, and the compiled crop model for many schedules
at once, which continues seasons from stored states where schedules share their beginning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ditrl.getoptis.cache import StateCache, find_nodes, load_states, store_states


class AquaCropYields:
    """AquaCrop-OSPy yields of one fixed schedule over several years, a `YieldModel`.

    The defaults reproduce `librun_aquacrop/run_aquacrop.py`, which the MATLAB code calls with
    `conf.startyear = 1982`, `conf.endyear = 2018` (Python's range, so 1982-2017): maize on sand at
    Champion, Nebraska (AquaCrop's `champion_climate.txt`, with rain), sown on 1 May, simulated to
    9 November, soil water at the wilting point at the start, schedule from 1 May (irrigation
    method 3). Pass other weather, years or soil to evaluate the experiment's own sites.
    """

    def __init__(
        self,
        weather: pd.DataFrame | None = None,
        years: Sequence[int] = range(1982, 2018),
        soil: str = "Sand",
        crop: str = "Maize",
        start: str = "05/01",
        end: str = "11/09",
        initial_water: str = "PWP",
    ) -> None:
        import ditrl.crop  # noqa: F401  (prepares the fork's import)
        from aquacrop.utils import get_filepath, prepare_weather

        if weather is None:
            weather = prepare_weather(get_filepath("champion_climate.txt"))
        self.weather = weather
        self.years, self.soil, self.crop = list(years), soil, crop
        self.start, self.end, self.initial_water = start, end, initial_water

    def __call__(self, depths_mm: np.ndarray) -> np.ndarray:
        from aquacrop import AquaCropModel, Crop, InitialWaterContent, IrrigationManagement, Soil

        yields = []
        for year in self.years:
            dates = pd.date_range(f"{year}/{self.start}", f"{year}/{self.end}")[: len(depths_mm)]
            # Built as in run_aquacrop.py (object columns), so AquaCrop reads the same table.
            schedule = pd.DataFrame([dates, depths_mm]).T
            schedule.columns = ["Date", "Depth"]
            model = AquaCropModel(
                sim_start_time=f"{year}/{self.start}",
                sim_end_time=f"{year}/{self.end}",
                weather_df=self.weather,
                soil=Soil(soil_type=self.soil),
                crop=Crop(self.crop, planting_date=self.start),
                initial_water_content=InitialWaterContent(
                    wc_type="Prop", method="Layer", depth_layer=[1], value=[self.initial_water]
                ),
                irrigation_management=IrrigationManagement(irrigation_method=3, Schedule=schedule),
            )
            model.run_model(till_termination=True)
            yields.append(model._outputs.final_stats["Dry yield (tonne/ha)"].to_numpy()[0])
        return np.asarray(yields, dtype=float)


class CompiledYields:
    """The yields of `AquaCropYields`, from the compiled crop model (ditrl.crop.season), for
    many schedules at once (`evaluate_many`).

    Same setup as AquaCropYields. The schedule is applied through irrigation method 5 with the
    same per-event cap (`MaxIrr`, 25 mm by default) instead of method 3: both compute
    min(MaxIrr, depth of the day). Every season starts from the model's initial state, before its
    first day, so that the schedule applies from the first day on. The yields are identical to
    AquaCropYields bit for bit on the same machine.

    Work that a schedule shares with one simulated before is not repeated: up to its first
    irrigated day every schedule follows the season without irrigation, whose state before each
    day is kept, and `evaluate_decisions` continues schedules made of decisions from the stored
    state after their longest known first decisions. The daily step is deterministic, so a
    season continued from a copy of its state ends exactly as one run from its start."""

    def __init__(self, years: Sequence[int] = range(1982, 2018), soil: str = "Sand",
                 crop: str = "Maize", start: str = "05/01", end: str = "11/09",
                 initial_water: str | dict = "PWP",
                 weather: str = "aquacrop:champion_climate.txt",
                 rain: bool = True, max_irr: float | None = None) -> None:
        """`max_irr` caps every single event (mm); None keeps AquaCrop's default of 25 mm, as
        the original setup does. `initial_water` is a water content of the whole profile ("PWP",
        "FC") or the keywords of AquaCrop's InitialWaterContent."""
        from ditrl.sites import Site
        from ditrl.crop.fork import new_model  # first: prepares the AquaCrop fork for import
        from aquacrop import IrrigationManagement  # noqa: I001
        from ditrl.crop.season import StartStates

        self.years = list(years)
        site = Site(name="getoptis", weather=weather, rain=rain, soil=soil, crop=crop,
                    planting_date=start, season_end=end,
                    initial_water_content=(initial_water if isinstance(initial_water, dict)
                                           else {"wc_type": "Prop", "method": "Layer",
                                                 "depth_layer": [1], "value": [initial_water]}),
                    train_years=self.years, val_years=[], test_years=[], budgets=[])

        cap = {} if max_irr is None else {"MaxIrr": float(max_irr)}

        def initialized(year: int):
            model = new_model(site, year, IrrigationManagement(irrigation_method=5, **cap))
            model._initialize()
            return model

        self.starts = StartStates(site, models=initialized)
        self._batch = None
        self.rainfed = self._rainfed()

    def _seasons(self, rows: int):
        """A batch of at least `rows` seasons, row r in year r % years (kept between calls), and
        its state records as raw bytes."""
        n_years = len(self.years)
        if self._batch is None or len(self._batch.state) < rows:
            size = max(rows, 2 * len(self._batch.state) if self._batch else 0)
            size = -(-size // n_years) * n_years
            self._batch = self.starts.batch([self.years[r % n_years] for r in range(size)])
        return self._batch, _raw(self._batch.state)

    def _rainfed(self) -> SeasonStates:
        """The state of every year's season before each day, without irrigation: entry
        [year, day] (the last one repeats the finished season)."""
        n_years = len(self.years)
        batch, raw = self._seasons(n_years)
        days = []
        while True:
            days.append(SeasonStates.of(batch, raw, np.arange(n_years)))
            if batch.finished[:n_years].all():
                break
            batch.advance(np.zeros(len(batch.state)), 1)
        return SeasonStates.stack(days, axis=1)

    def _start(self, n: int, first_day: np.ndarray):
        """The batch with n schedules x years seasons, each at the state before day first_day
        (per schedule) of the season without irrigation; the rows after them are finished."""
        n_years = len(self.years)
        batch, raw = self._seasons(n * n_years)
        day = np.minimum(np.repeat(first_day, n_years), self.rainfed.t_now.shape[1] - 1)
        self.rainfed.take((np.tile(np.arange(n_years), n), day)).put(batch, raw,
                                                                     np.arange(n * n_years))
        batch.finished[n * n_years:] = True
        return batch, raw

    def evaluate_many(self, depths_mm: np.ndarray) -> np.ndarray:
        """Yields [n schedules, years] for daily depths [n, days] from the start date."""
        depths_mm = np.ascontiguousarray(np.atleast_2d(depths_mm), dtype=float)
        n, n_years = len(depths_mm), len(self.years)
        wet = depths_mm != 0
        first = np.where(wet.any(axis=1), wet.argmax(axis=1), depths_mm.shape[1])
        batch, _ = self._start(n, first)
        # Rows after the n x years seasons are finished, so they never read their schedule row.
        batch.run_schedules(np.repeat(depths_mm, n_years, axis=0))
        return batch.final[:n * n_years, 0].reshape(n, n_years).copy()

    def evaluate_decisions(self, decisions: np.ndarray, first_day: int, interval: int,
                           cache: StateCache) -> np.ndarray:
        """Yields [n schedules, years] of schedules that irrigate decisions[i, j] mm on day
        first_day + j * interval and nothing on any other day. A season starts from the stored
        state after its longest first decisions found in `cache`, runs one decision at a time
        and stores the state after each decision it adds."""
        decisions = np.ascontiguousarray(np.atleast_2d(decisions), dtype=float)
        n, n_decisions = decisions.shape
        n_years = len(self.years)
        m = n * n_years
        batch, raw = self._start(n, np.full(n, first_day))
        cache.prepare((tuple(self.years), first_day, interval), raw.shape[1],
                      batch.final.shape[1], m * n_decisions)
        start = np.empty(m, np.int64)   # decisions already behind the stored state
        node = np.empty(m, np.int64)    # the cache's node of the decisions so far
        find_nodes(cache.children, n_years, decisions, start, node)
        batch.finished[:m] |= start > 0   # until their own decision comes up
        depth = np.zeros(len(batch.state))
        for j in range(n_decisions + 1):
            load_states(j, start, node, n_years, cache.state, cache.t_now, cache.finished,
                        cache.final, raw, batch.t_now, batch.finished, batch.final)
            if j == n_decisions:
                break
            depth[:m] = np.repeat(decisions[:, j], n_years)
            batch.advance(depth, interval)
            store_states(j, start, node, n_years, decisions, cache.children, cache.count,
                         cache.state, cache.t_now, cache.finished, cache.final, raw, batch.t_now,
                         batch.finished, batch.final)
        batch.advance(np.zeros(len(batch.state)), _REST_OF_SEASON)
        return batch.final[:m, 0].reshape(n, n_years).copy()

    def __call__(self, depths_mm: np.ndarray) -> np.ndarray:
        return self.evaluate_many(depths_mm[None])[0]


_REST_OF_SEASON = 10**6   # days for SeasonBatch.advance: every season finishes before


def _raw(records: np.ndarray) -> np.ndarray:
    """A structured array as one row of bytes per record (plain copies, no field-wise casts)."""
    return records.view(np.uint8).reshape(len(records), -1)


@dataclass
class SeasonStates:
    """Everything that continues a season of a SeasonBatch: the state record (as bytes), the day,
    the finished flag and the final values."""

    state: np.ndarray
    t_now: np.ndarray
    finished: np.ndarray
    final: np.ndarray

    @classmethod
    def of(cls, batch, raw: np.ndarray, rows: np.ndarray) -> SeasonStates:
        return cls(raw[rows], batch.t_now[rows], batch.finished[rows], batch.final[rows])

    @classmethod
    def stack(cls, parts: list[SeasonStates], axis: int) -> SeasonStates:
        return cls(*(np.stack([getattr(p, f) for p in parts], axis=axis)
                     for f in ("state", "t_now", "finished", "final")))

    def take(self, index) -> SeasonStates:
        return SeasonStates(self.state[index], self.t_now[index], self.finished[index],
                            self.final[index])

    def put(self, batch, raw: np.ndarray, rows: np.ndarray) -> None:
        raw[rows] = self.state
        batch.t_now[rows] = self.t_now
        batch.finished[rows] = self.finished
        batch.final[rows] = self.final

