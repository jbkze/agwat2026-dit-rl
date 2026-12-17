"""`python -m ditrl.getoptis`: a quick self-check of the port's arithmetic and one toy run. The
bit-for-bit comparison with Octave lives outside."""

import numpy as np

from ditrl.getoptis.algorithm import MatlabRandom, Settings, matlab_quantile, mround, randfixedsum
from ditrl.getoptis.runs import run

assert mround(np.array([2.5, -2.5, 0.49999999999999994])).tolist() == [3.0, -3.0, 0.0]
assert matlab_quantile(np.arange(1.0, 11.0), 0.1) == 1.5  # values sit at (i - 0.5)/n
x = randfixedsum(40, 800e3, 1e3, 50e3, MatlabRandom(1))
assert abs(x.sum() - 800e3) < 1e-6 and x.min() >= 1e3 and x.max() <= 50e3
toy = run(lambda dv: np.array([np.minimum(dv, 10.0).sum()]), Settings(200, 2), MatlabRandom(1))
print(f"toy run: {toy.generation - 1} generations, {toy.evaluations} evaluations")
