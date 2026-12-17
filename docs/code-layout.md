# Code layout (target of the restructuring, 2026-12-17)

Working plan for branch `unified`. Each package is self-contained, has a short public API in its
`__init__.py`, and follows the same pattern where it fits:

    <package>/__init__.py     what the package does and its public names
    <package>/settings.py     plan settings as frozen dataclasses (where the package has settings)
    <package>/... core        the computation (compiled with numba where speed matters)
    <package>/run.py          the plan-driven job loop behind the command line
    <package>/check.py        exact self-checks against recorded references

## Packages

| Package | Holds | From |
|---|---|---|
| `ditrl.crop` | the AquaCrop crop model of this study: parameters and setup, state, the daily processes, the daily step over a batch of seasons, reference check against the AquaCrop-OSPy fork, speed | `compiled/`, `sites.py`, `golden.py`, `speed.py` |
| `ditrl.training` | DRL: environments, observations, rewards, the batched PPO trainer (network kernels, fast math, GPU update), rollouts, the stable-baselines3 trainer, checks | `batch/`, `env.py`, `observations.py`, `drl.py` |
| `ditrl.getoptis` | GET-OPTIS: the MATLAB port, which stays the reference (`algorithm.py`), the same operators compiled (`compiled.py`), single runs, many runs side by side and runs over processes (`runs.py`), the yield models (`yields.py`) and the cache of season states (`cache.py`) | `getoptis.py`, `getoptis_compiled.py` |
| `ditrl.oracle` | the oracle experiments: the plan settings (`settings.py`), cases, their yield models and the decoding onto the agents' action spaces (`cases.py`), the rounds of runs per case and the resumable job loop of both oracles (`run.py`), the two searches (`getoptis.py`, `cma.py`), and the pymoo GA of E0 (`pymoo_ga.py`) | `getoptis_oracle.py`, `cma_oracle.py`, `oracle.py` |
| `ditrl` (top) | experiment plan, job store, runner, tasks, rules, export, command line | unchanged files |
| `ditrl.analysis`, `ditrl.report` | figures, tables, reports | unchanged |

## Contract

Every step keeps the numbers bit for bit on this machine (Apple M3). Before the first move the
following references were recorded from `unified` at tag `baseline-unified`:

- `ditrl golden record` (448 reference seasons from the fork), `golden compare` for the ports and
  the compiled step: all identical.
- `ditrl batch check`: identical. `ditrl batch regress record` (12 short trainings).
- `ditrl getoptis oracle --limit 2` and `ditrl cma oracle --limit 2` into a scratch runs folder.
- `scratch/regress.py record unified` (stable-baselines3 traces and trainings).

Code that replicates x86 bits (`fastmath`, `blas`, the AVX-512 branches, the OpenCL kernels) does
not run on the M3. It moves unchanged and needs `ditrl batch regress compare` on an x86 machine.
