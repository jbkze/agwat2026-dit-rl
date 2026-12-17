"""Everything that touches the AquaCrop-OSPy fork: the model of one season, started seasons and
whole seasons with a fixed schedule.

Every method builds its model here, so DRL agents, rules and the oracles solve exactly the same
simulation problem.
"""

from __future__ import annotations

import copy
from functools import cache

import numpy as np
import pandas as pd

import ditrl.crop  # noqa: F401  (sets the fork's DEVELOPMENT mode before aquacrop is imported)
from aquacrop import (AquaCropModel, Crop, InitialWaterContent,  # noqa: I001
                      IrrigationManagement, Soil)
from aquacrop.utils import get_filepath, prepare_weather
from ditrl.paths import REPO
from ditrl.sites import Site

PACKAGED_WEATHER = "aquacrop:"  # prefix of weather files shipped with AquaCrop-OSPy
# Irrigation method 5 applies whatever depth the caller sets for the next day; the cap on a single
# application must not bind, because the caller already limits it.
DEPTH_SET_BY_CALLER = 5
NO_SINGLE_DEPTH_CAP_MM = 1000.0
SCHEDULE = 3  # irrigation method: a fixed table of dates and depths


@cache
def load_weather(source: str, rain: bool) -> pd.DataFrame:
    """Daily weather, read once per process. Without rain, precipitation is set to 0."""
    if source.startswith(PACKAGED_WEATHER):
        df = prepare_weather(get_filepath(source.removeprefix(PACKAGED_WEATHER)))
    else:
        df = pd.read_csv(REPO / source, parse_dates=["Date"])
        df = df[["MinTemp", "MaxTemp", "Precipitation", "ReferenceET", "Date"]]
    return df if rain else df.assign(Precipitation=0.0)


def new_model(site: Site, year: int, irrigation: IrrigationManagement) -> AquaCropModel:
    """AquaCrop model of one season of `site` in `year`, not started yet."""
    return AquaCropModel(
        sim_start_time=f"{year}/{site.planting_date}",
        sim_end_time=f"{year}/{site.season_end}",
        weather_df=load_weather(site.weather, site.rain),
        soil=Soil(soil_type=site.soil),
        crop=Crop(site.crop, planting_date=site.planting_date),
        initial_water_content=InitialWaterContent(**site.initial_water_content),
        irrigation_management=irrigation,
    )


class SeasonStarts:
    """Started season models whose daily irrigation depth is set by the caller.

    Building and initializing a model takes about 20 times longer than copying a started one, so
    the first season of each year is kept as a template and every later one is a deep copy of it.
    The copy starts from exactly the same state; the weather table is shared, not copied."""

    def __init__(self, site: Site):
        self.site = site
        self._templates: dict[int, AquaCropModel] = {}

    def __call__(self, year: int) -> AquaCropModel:
        if year not in self._templates:
            irrigation = IrrigationManagement(irrigation_method=DEPTH_SET_BY_CALLER,
                                              MaxIrr=NO_SINGLE_DEPTH_CAP_MM)
            model = new_model(self.site, year, irrigation)
            model.run_model(num_steps=1, initialize_model=True)
            self._templates[year] = model
        template = self._templates[year]
        return copy.deepcopy(template, {id(template.weather_df): template.weather_df})


_STARTS: dict[str, SeasonStarts] = {}


def season_starts(site: Site) -> SeasonStarts:
    """The season starts of a site, shared by every environment in this process."""
    if site.name not in _STARTS:
        _STARTS[site.name] = SeasonStarts(site)
    return _STARTS[site.name]


def season_result(model: AquaCropModel) -> dict:
    """Yield, applied water and crop death of a finished season."""
    stats = model._outputs.final_stats
    return {
        "yield_t_ha": float(stats["Dry yield (tonne/ha)"].iloc[0]),
        "irrigation_mm": float(stats["Seasonal irrigation (mm)"].iloc[0]),
        "crop_dead": bool(model._init_cond.crop_dead),
    }


def simulate_schedule(site: Site, year: int, daily_depths: np.ndarray) -> dict:
    """A whole season with a fixed irrigation schedule (mm per day from planting)."""
    dates = pd.date_range(f"{year}/{site.planting_date}", periods=len(daily_depths))
    schedule = pd.DataFrame({"Date": dates, "Depth": np.asarray(daily_depths, float)})
    # AquaCrop caps every scheduled event at MaxIrr (25 mm by default); the schedule sets the depth.
    irrigation = IrrigationManagement(irrigation_method=SCHEDULE, Schedule=schedule,
                                      MaxIrr=NO_SINGLE_DEPTH_CAP_MM)
    model = new_model(site, year, irrigation)
    model.run_model(till_termination=True)
    return season_result(model)

