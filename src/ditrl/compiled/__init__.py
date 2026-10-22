"""Compiled ports of AquaCrop-OSPy functions (fork 818b781).

Each port computes what the fork's Python function computes, compiled with numba. `use_compiled`
puts ports in place of the functions that the fork's daily step calls, so a season runs with them
unchanged otherwise. `ditrl golden compare` checks the ports against reference seasons recorded
with the fork itself.
"""

from __future__ import annotations

import contextlib

import ditrl.sites  # noqa: F401  (sets the fork's DEVELOPMENT mode before aquacrop is imported)
from aquacrop.timestep import run_single_timestep as daily_step
from ditrl.compiled import (canopy_cover, germination, growing_degree_day, growth_stage,
                            root_development, soil_evaporation)

# name in the fork's daily step -> replacement with the fork's arguments
PORTS = {
    "soil_evaporation": soil_evaporation.call_from_fork,
    "growing_degree_day": growing_degree_day.call_from_fork,
    "germination": germination.call_from_fork,
    "growth_stage": growth_stage.call_from_fork,
    "root_development": root_development.call_from_fork,
    "canopy_cover": canopy_cover.call_from_fork,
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
