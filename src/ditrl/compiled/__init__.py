"""Compiled ports of AquaCrop-OSPy functions (fork 818b781).

Each port computes what the fork's Python function computes, compiled with numba. `use_compiled` puts ports in place of the functions that the fork's daily step calls, so a season runs with them unchanged otherwise. `ditrl golden compare` checks the ports against reference seasons recorded with the fork itself.
"""

from __future__ import annotations

import contextlib

import ditrl.sites  # noqa: F401  (sets the fork's DEVELOPMENT mode before aquacrop is imported)
from aquacrop.timestep import run_single_timestep as daily_step
from ditrl.compiled import (HIref_current_day, biomass_accumulation, canopy_cover, capillary_rise,
                            check_groundwater_table, drainage, germination, groundwater_inflow,
                            growing_degree_day, growth_stage, harvest_index, infiltration,
                            irrigation, pre_irrigation, rainfall_partition, root_development,
                            soil_evaporation, transpiration)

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
