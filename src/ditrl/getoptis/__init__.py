"""GET-OPTIS, the genetic algorithm for one irrigation schedule per season, ported from MATLAB.

    algorithm.py   the line-by-line port of the MATLAB code: settings, random primitives,
                   arithmetic, operators and the algorithm (the reference)
    compiled.py    the same operators compiled with numba, bit for bit
    runs.py        one run, and many runs side by side (port or compiled)
    yields.py      the yield model: the compiled crop model for many schedules at once
    cache.py       season states by the decisions that led to them, for the compiled model
    __main__.py    a quick self-check (python -m ditrl.getoptis)
"""

from ditrl.getoptis.algorithm import MatlabRandom, Result, Settings
from ditrl.getoptis.cache import StateCache
from ditrl.getoptis.runs import run, run_many
from ditrl.getoptis.yields import CompiledYields

__all__ = ["CompiledYields", "MatlabRandom", "Result", "Settings", "StateCache", "run", "run_many"]
