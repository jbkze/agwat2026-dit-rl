"""The AquaCrop crop model of this study.

    season.py    the compiled daily step over a batch of seasons (StartStates, SeasonBatch)
    processes/   the daily processes of the step, compiled ports of the fork's solver functions
    records.py   the records of a batch (site, crop, state, scratch), read from started models
    pyfloat.py   CPython's and numpy's float arithmetic where numba's differs
    fork.py      everything that touches the AquaCrop-OSPy fork (setup, whole seasons)
    golden.py    reference seasons of the fork and the exact comparison against them
    speed.py     seasons per second, fork against compiled step

Importing the package prepares the fork's import and checks numpy's math.
"""

import math
import os

import numba.pycc.platform
import numpy as np

import ditrl

# The AquaCrop fork imports the Python source of its solver functions in DEVELOPMENT mode.
# Without it, the fork expects ahead-of-time compiled modules that it does not ship.
os.environ.setdefault("DEVELOPMENT", "DEVELOPMENT")
# At import time the fork still creates numba's ahead-of-time build objects, which look for a
# C compiler. Nothing is compiled ahead of time in DEVELOPMENT mode, so the check is skipped.
numba.pycc.platform.external_compiler_works = lambda: True


def _check_numpy_math() -> None:
    """The ports compute exp, log, log10 and power with the C library, as CPython's math module
    does. The fork calls numpy for them, so numpy must give the same numbers, or ports and fork
    differ in the last bit (numpy's AVX-512 routines on Linux do; see ditrl/__init__.py)."""
    xs = np.linspace(-3.0, 3.0, 1001).tolist()
    ys = np.linspace(0.01, 50.0, 1001).tolist()
    for x, y in zip(xs, ys):
        if (float(np.exp(x)) != math.exp(x) or float(np.log(y)) != math.log(y)
                or float(np.log10(y)) != math.log10(y) or float(np.power(y, 0.1)) != y ** 0.1):
            raise RuntimeError(
                "numpy computes exp, log or power differently from the C library, so the compiled "
                "crop model would not match the fork. Import ditrl before numpy, or set "
                f"NPY_DISABLE_CPU_FEATURES={ditrl.NUMPY_AVX512!r} in the environment.")


_check_numpy_math()
