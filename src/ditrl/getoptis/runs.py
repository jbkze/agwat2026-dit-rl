"""Running GET-OPTIS: one run, many runs side by side in one process, runs over processes.

`run_many` advances its runs one generation at a time and hands the new schedules of every run to
the yield model in one call. Plain `MatlabRandom` streams go through the compiled operators, a
replayed stream through the Python port; both give the same numbers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import set_num_threads

from ditrl.getoptis import compiled as gc
from ditrl.getoptis.algorithm import MatlabRandom, Result, Settings, get_optis
from ditrl.getoptis.yields import CompiledYields

YieldModel = Callable[[np.ndarray], np.ndarray]
"""Daily irrigation depths in mm for the season -> one yield per simulated year."""


def run(model: YieldModel, st: Settings = Settings(), rng: MatlabRandom | None = None) -> Result:
    """GET_OPTIS_2019.m: maximise `quantile(model(schedule), st.quantile)` over one season."""
    return run_many(model, [st], [rng or MatlabRandom()])[0]


def run_many(model: YieldModel, settings: Sequence[Settings],
             rngs: Sequence[MatlabRandom]) -> list[Result]:
    """Several GET-OPTIS runs on one yield model (for example other budgets or seeds), side by
    side. Each run is exactly `run` with its settings and random stream.

    The runs advance one generation at a time, and a model with an `evaluate_many(calendars)`
    method (one row of daily depths in mm per schedule -> one row of yields per schedule) gets
    the new schedules of every run of a generation in one call; other models are called once per
    schedule. Within a generation no step reads the objective of another slot of the same
    generation (tournaments and mates come from the previous one), so evaluating the slots after
    the generation's random draws instead of in between changes no draw and no result.

    Runs with plain `MatlabRandom` streams go through the compiled operators
    (`ditrl.getoptis.compiled`), which give the same results; a replayed stream (a subclass)
    goes through the Python port (`ditrl.getoptis.algorithm`)."""
    if all(type(rng) is MatlabRandom for rng in rngs):
        return _run_many_compiled(model, settings, rngs)
    runs = [get_optis(st, rng) for st, rng in zip(settings, rngs)]
    requests = [next(r) for r in runs]
    results: list[Result | None] = [None] * len(runs)
    while any(r is None for r in results):
        open_runs = [i for i, r in enumerate(results) if r is None]
        rows = [requests[i] for i in open_runs]
        if any(len(r) for r in rows):
            yields = _yields(model, np.vstack([r for r in rows if len(r)]))
        at = 0
        for i, r in zip(open_runs, rows):
            answer = yields[at:at + len(r)] if len(r) else np.zeros((0, 0))
            at += len(r)
            try:
                requests[i] = runs[i].send(answer)
            except StopIteration as stop:
                results[i] = stop.value
    return results


def _yields(model: YieldModel, rows: np.ndarray) -> np.ndarray:
    """One row of yields per row of daily depths (mm)."""
    if hasattr(model, "evaluate_many"):
        return np.asarray(model.evaluate_many(rows), dtype=float)
    return np.vstack([np.asarray(model(row), dtype=float) for row in rows])


def _run_many_compiled(model: YieldModel, settings: Sequence[Settings],
                       rngs: Sequence[MatlabRandom]) -> list[Result]:
    """run_many with the compiled operators: the same generations, draws and model calls."""
    pars = [gc.params(st) for st in settings]
    gens = [rng.gen for rng in rngs]
    count = len(settings)

    # :123-190, the random initial schedules, evaluated together; the best `popsize` stay
    initial = [gc.initial(g, p) for g, p in zip(gens, pars)]
    yields = _yields(model, np.vstack([c / st.multi for c, st in zip(initial, settings)]))
    res, irrs = [], []
    at = 0
    for c, st, p in zip(initial, settings, pars):
        values = np.zeros(len(c))
        gc.objectives(yields[at:at + len(c)], st.quantile, values, np.arange(len(c)))
        at += len(c)
        keep = np.argsort(-values, kind="stable")[:p.popsize]
        res.append(np.zeros(max(p.endgen, 1) * p.popsize))
        irrs.append(np.zeros((len(res[-1]), p.season)))
        res[-1][:p.popsize] = values[keep]
        irrs[-1][:p.popsize] = c[keep]
    evaluations = [p.initial_size for p in pars]
    generation = [1] * count
    pending = [np.empty(p.popsize, np.int64) for p in pars]
    results: list[Result | None] = [None] * count
    while any(r is None for r in results):
        asked = []
        for i in range(count):
            if results[i] is not None:
                continue
            n = gc.generation(gens[i], pars[i], res[i], irrs[i], generation[i], pending[i])
            if n < 0:
                end = generation[i] * pars[i].popsize
                results[i] = Result(res[i][:end].copy(), irrs[i][:end].copy(), generation[i],
                                    evaluations[i])
                continue
            asked.append((i, pending[i][:n].copy()))
            evaluations[i] += n
            generation[i] += 1
        asked = [(i, slots) for i, slots in asked if len(slots)]
        if not asked:
            continue
        yields = _yields(model, np.vstack([irrs[i][slots] / settings[i].multi
                                           for i, slots in asked]))
        at = 0
        for i, slots in asked:
            gc.objectives(yields[at:at + len(slots)], settings[i].quantile, res[i], slots)
            at += len(slots)
    return results


def _run_chunk(model_kwargs: dict, settings: list[Settings], seeds: list[int]) -> list[Result]:
    """One worker of run_parallel: its own compiled model, its runs side by side, one thread."""
    set_num_threads(1)
    model = CompiledYields(**model_kwargs)
    return run_many(model, settings, [MatlabRandom(s) for s in seeds])


def run_parallel(model_kwargs: dict, settings: Sequence[Settings], seeds: Sequence[int],
                 workers: int) -> list[Result]:
    """run_many spread over `workers` processes, each with its own CompiledYields(**model_kwargs).
    With many runs much of the time goes to the operators of the genetic algorithm, which this
    spreads over the cores. Each run is still exactly `run` with its settings and seed."""
    chunks = [c for c in np.array_split(np.arange(len(settings)), workers) if len(c)]
    with ProcessPoolExecutor(len(chunks)) as pool:
        futures = [pool.submit(_run_chunk, model_kwargs, [settings[i] for i in c],
                               [int(seeds[i]) for i in c]) for c in chunks]
        parts = [f.result() for f in futures]
    return [r for part in parts for r in part]
