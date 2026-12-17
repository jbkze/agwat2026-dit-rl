"""Everything that touches the AquaCrop-OSPy fork: the model of one season, started seasons,
whole seasons with a fixed schedule, and the compiled ports in place of the fork's own functions.

Every method builds its model here, so DRL agents, rules and the oracles solve exactly the same
simulation problem. `use_compiled` puts ports in place of the functions that the fork's daily
step calls, so a season runs with them unchanged otherwise; `ditrl golden compare` checks the
ports against reference seasons recorded with the fork itself.
"""

from __future__ import annotations

import contextlib
import copy
from functools import cache

import numpy as np
import pandas as pd

import ditrl.crop  # noqa: F401  (sets the fork's DEVELOPMENT mode before aquacrop is imported)
from aquacrop import AquaCropModel, Crop, InitialWaterContent, IrrigationManagement, Soil  # noqa: I001
from aquacrop.timestep import run_single_timestep as daily_step
from aquacrop.utils import get_filepath, prepare_weather
from ditrl.crop.processes import (HIref_current_day, biomass_accumulation, canopy_cover,
                                  capillary_rise, check_groundwater_table, drainage, germination,
                                  groundwater_inflow, growing_degree_day, growth_stage,
                                  harvest_index, infiltration, irrigation, pre_irrigation,
                                  rainfall_partition, root_development, soil_evaporation,
                                  transpiration)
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


# name in the fork's daily step -> replacement with the fork's arguments, in the order of the step
PORTS = {
    "check_groundwater_table": check_groundwater_table.call_from_fork,
    "growing_degree_day": growing_degree_day.call_from_fork,
    "root_development": root_development.call_from_fork,
    "pre_irrigation": pre_irrigation.call_from_fork,
    "drainage": drainage.call_from_fork,
    "rainfall_partition": rainfall_partition.call_from_fork,
    "irrigation": irrigation.call_from_fork,
    "infiltration": infiltration.call_from_fork,
    "capillary_rise": capillary_rise.call_from_fork,
    "germination": germination.call_from_fork,
    "growth_stage": growth_stage.call_from_fork,
    "canopy_cover": canopy_cover.call_from_fork,
    "soil_evaporation": soil_evaporation.call_from_fork,
    "transpiration": transpiration.call_from_fork,
    "groundwater_inflow": groundwater_inflow.call_from_fork,
    "HIref_current_day": HIref_current_day.call_from_fork,
    "biomass_accumulation": biomass_accumulation.call_from_fork,
    "harvest_index": harvest_index.call_from_fork,
}


@contextlib.contextmanager
def use_compiled(names: list[str]):
    """Run the fork's daily step with the ports `names` instead of its own functions."""
    unknown = sorted(set(names) - set(PORTS))
    if unknown:
        raise KeyError(f"no compiled port for {unknown}; ports: {sorted(PORTS)}")
    originals = {name: getattr(daily_step, name) for name in names}
    for name in names:
        setattr(daily_step, name, PORTS[name])
    try:
        yield
    finally:
        for name, func in originals.items():
            setattr(daily_step, name, func)
