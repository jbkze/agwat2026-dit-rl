"""Self-test of an installation (`ditrl selftest`), on macOS or Linux.

It writes nothing into the repository and needs no recorded references, so it runs on any new
machine or container:

    kernels    the tiled matrix products of the trainer against the same sums one element at a
               time, and on macOS arm64 the vectorized tanh against the C library's tanhf
    crop       every reference season (plan section `golden`) through the AquaCrop fork and
               through the compiled daily step, compared number by number in memory
    batch      BatchEnv against IrrigationEnv on short seasons (as `ditrl batch check`)
    training   the smallest reference group of `ditrl batch regress` trained twice, identical
    oracles    one case each of the GET-OPTIS and the CMA-ES oracle, in a temporary folder

The machine's own references (`golden record`, `batch regress record`) then pin its numbers;
results of different machines are not expected to agree bit for bit.
"""

from __future__ import annotations

import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np

from ditrl.plan import Plan


def _machine() -> str:
    import llvmlite.binding as llvm
    import numba
    features = llvm.get_host_cpu_features()   # empty on Apple silicon
    vector = " ".join(f for f in ("avx2", "fma", "avx512f") if features.get(f))
    return (f"{platform.system()} {platform.machine()}, {llvm.get_host_cpu_name()}"
            f"{', ' + vector if vector else ''}, Python {platform.python_version()}, "
            f"numpy {np.__version__}, numba {numba.__version__}")


def _kernels(plan: Plan) -> bool:
    from ditrl.training.kernels import blas, tanh
    tried, bad = blas.check_tiles()
    print(f"kernels: {tried - bad} of {tried} tiled products identical to the sums one at a time")
    ok = bad == 0
    if tanh.APPLE:
        differ = tanh.check()
        print(f"kernels: tanh {'identical to' if differ == 0 else 'DIFFERS FROM'} the C library's "
              f"tanhf on 2^24 values ({differ} differ)")
        ok = ok and differ == 0
    return ok


def _crop(plan: Plan) -> bool:
    from ditrl.crop import golden
    chosen, fork, fork_seconds = golden.run_cases(plan, compiled=False)
    _, compiled, compiled_seconds = golden.run_cases(plan, compiled=True)
    differ = 0
    for season_fork, season in zip(fork, compiled):
        days = len(season_fork["state/dap"])
        for key, values in season.items():
            ref = season_fork[key] if key == "final" else season_fork[key][:days]
            if ref.shape != values.shape or not np.array_equal(ref, values, equal_nan=True):
                differ += 1
                break
    print(f"crop: {len(chosen) - differ} of {len(chosen)} seasons identical to the fork "
          f"({fork_seconds * 1000:.1f} ms per season in the fork, "
          f"{compiled_seconds * 1000:.1f} ms compiled, one at a time)")
    return differ == 0


def _batch(plan: Plan) -> bool:
    from ditrl.training.check import check
    ok = check(plan)
    print(f"batch: BatchEnv {'equals' if ok else 'DIFFERS FROM'} IrrigationEnv")
    return ok


def _training(plan: Plan) -> bool:
    from ditrl.training import regress
    name = "tunis_continuous"
    site, group, jobs = regress._groups(plan)[name]
    runs = []
    t0 = time.perf_counter()
    for _ in range(2):
        outcomes, arrays = regress._train(site, group, jobs)
        runs.append((json.dumps(regress._exact(outcomes)), arrays))
    same = runs[0][0] == runs[1][0] and all(np.array_equal(runs[0][1][k], runs[1][1][k])
                                            for k in runs[0][1])
    print(f"training: {name} trained twice, {'identical' if same else 'DIFFERENT'} "
          f"({time.perf_counter() - t0:.0f} s)")
    return same


def _oracles(plan: Plan) -> bool:
    from ditrl.oracle.run import run
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for section in ("getoptis_oracle", "cma_oracle"):
            t0 = time.perf_counter()
            out = Path(tmp) / section
            run(plan, out, workers=1, limit=1, section=section)
            lines = (out / "cases.jsonl").read_text().splitlines()
            best = json.loads(lines[0])["best_yield_t_ha"] if lines else None
            ok = ok and best is not None
            print(f"oracle: {section}, one case, best {best:.3f} t/ha "
                  f"({time.perf_counter() - t0:.0f} s)" if best is not None
                  else f"oracle: {section} solved no case")
    return ok


def selftest(plan: Plan) -> bool:
    """Runs every part, prints one line per part; True if all passed."""
    print(_machine())
    results = [part(plan) for part in (_kernels, _crop, _batch, _training, _oracles)]
    print("selftest: " + ("passed" if all(results) else "FAILED"))
    return all(results)
