# Code layout

The package `ditrl` (in `src/ditrl/`) holds four subpackages, one per part of the work, and the code
that runs the experiment plan. Each subpackage lists its modules in its `__init__.py`.

| Package | Holds |
|---|---|
| `ditrl.crop` | The AquaCrop crop model of this study, compiled with numba. `season.py` runs the daily step over a batch of seasons (`StartStates`, `SeasonBatch`). `processes/` holds the daily processes (development, roots, drainage, runoff, irrigation, infiltration, germination, canopy, evaporation, transpiration, biomass, harvest index), and `records.py` holds the records of a batch (site, crop, state). `fork.py` is the only module that touches the AquaCrop-OSPy fork: the season setup, started seasons for the gymnasium environment, and whole seasons with a fixed schedule. `golden.py` compares the compiled step with the fork, and `speed.py` measures it. |
| `ditrl.training` | DRL training. `spec.py` defines the environment (budget handling, reward, profit), `observations.py` its features, `env.py` the gymnasium environment on the fork, and `sb3.py` the stable-baselines3 trainer of `ditrl run`. The batched trainer of `ditrl batch run` consists of `batch_env.py` (many environments on the compiled crop model), `ppo.py` (the agents of a group), `rollout.py`, `train.py` and `run.py`. Its compiled numerics are in `kernels/` (`fused.py` for the network passes and the PPO update, `blas.py` for the matrix products). `check.py` and `regress.py` are its checks. |
| `ditrl.getoptis` | GET-OPTIS, ported from MATLAB. `algorithm.py` is the line-by-line port and the reference, `compiled.py` holds the same operators compiled, and `runs.py` holds single runs and many runs side by side. `yields.py` evaluates many schedules at once on the compiled crop model, and `cache.py` keeps the season states that schedules share. |
| `ditrl.oracle` | The oracles. `settings.py` reads a plan section, and `cases.py` builds the cases and decodes schedules onto the agents' action spaces. `run.py` runs a case's searches in rounds and the cases over worker processes, resumably. `getoptis.py` and `cma.py` are the two searches, and `pymoo_ga.py` is the genetic algorithm of experiment E0. |
| `ditrl` (top) | The experiment plan (`plan.py`, `sites.py`), job store, runner, tasks, rules, export, the command line (`cli.py`) and the self-test (`selftest.py`). |
| `ditrl.analysis`, `ditrl.report` | Figures, tables and reports. |

## Platforms and checks

The code runs on macOS (Apple silicon) and Linux (arm64 and x86_64). Windows is not supported.

Repeated runs on one machine give the same numbers bit for bit. Other machines round some
floating-point operations differently, so each machine records its own references:

| Command | Checks |
|---|---|
| `ditrl selftest` | a new machine or container, without references: the compiled crop step against the fork, BatchEnv against IrrigationEnv, one training run twice, one case of each oracle |
| `ditrl golden record`, `ditrl golden compare` | the compiled crop step against 448 reference seasons of the fork, every number of every day |
| `ditrl batch check` | BatchEnv against IrrigationEnv, step by step |
| `ditrl batch regress record`, `compare` | twelve short trainings of the batched trainer, every weight and every reported number |
| `python -m ditrl.getoptis` | the compiled GET-OPTIS operators against the MATLAB port |

A change that should leave the numbers alone must pass `golden compare` and
`batch regress compare` against references recorded before the change.
