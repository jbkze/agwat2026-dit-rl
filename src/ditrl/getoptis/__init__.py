"""GET-OPTIS, the genetic algorithm for one irrigation schedule per season, ported from MATLAB.

    algorithm.py   the line-by-line port of the MATLAB code: settings, random primitives,
                   arithmetic, operators and the algorithm (the reference)
    compiled.py    the same operators compiled with numba, bit for bit
    runs.py        one run, many runs side by side (port or compiled), runs over processes
    yields.py      yield models: AquaCrop-OSPy, and the compiled crop model for many schedules
    cache.py       season states by the decisions that led to them, for the compiled model
    __main__.py    a quick self-check (python -m ditrl.getoptis)
"""

from ditrl.getoptis.algorithm import MatlabRandom, Result, Settings
from ditrl.getoptis.cache import StateCache
from ditrl.getoptis.runs import run, run_many, run_parallel
from ditrl.getoptis.yields import AquaCropYields, CompiledYields

__all__ = ["AquaCropYields", "CompiledYields", "MatlabRandom", "Result", "Settings", "StateCache",
           "run", "run_many", "run_parallel"]
