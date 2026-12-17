"""Command line entry point.

    ditrl list    stage1                       jobs of a selection, and how many are done
    ditrl run     stage1 --workers 8           run them; resumable
    ditrl run     stage1 --shard 2/3           one of three equal parts, e.g. one per machine
    ditrl export  stage1                       result tables of the finished jobs -> results/
    ditrl report                               figures, tables and README block from results/
    ditrl assets  stage | export | check       paper figures, tables and macros from results/
    ditrl golden  record | compare             reference seasons of the crop model, compiled step
    ditrl speed   [--with-golden]              seasons per second, fork against compiled step
    ditrl batch   check | run <selection>      DRL training in batches of agents (ditrl.training)
    ditrl batch   regress record | compare     reference trainings of the batched trainer
    ditrl getoptis oracle [--workers N]        GET-OPTIS oracle of every year and budget
    ditrl cma     oracle [--workers N]         CMA-ES oracle of every year, budget, action space
    ditrl selftest                             does this machine run everything (macOS, Linux)

A selection is any mix of stages ("stage1") and experiment names from config/plan.yaml.
`--runs` sets the folder of the raw job results (default runs/); the runs of several machines
merge by copying their jobs/ and manifests/ folders into one.
"""

import os

# One math thread per process, set before numpy and torch are imported; workers inherit it.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

from ditrl.paths import PLAN, RESULTS, RUNS  # noqa: E402
from ditrl.plan import Plan, shard  # noqa: E402
from ditrl.store import Store  # noqa: E402

RESERVED_CORES = 2   # default workers: all cores but these, for the system and the main process


def usable_cpus() -> int:
    """CPUs this process may run on (a container or taskset may allow fewer than the machine has)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:   # macOS
        return os.cpu_count() or 1


def fast_cores() -> int:
    """Cores that carry the heavy work: on Apple silicon the performance cores
    (hw.perflevel0.physicalcpu; the efficiency cores are about half as fast, and a process on one
    of them holds up the others at the end), elsewhere every CPU this process may use."""
    if sys.platform == "darwin":
        import subprocess
        try:
            out = subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                                 capture_output=True, text=True, timeout=5).stdout
            return max(1, int(out))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return usable_cpus()


def _batch_workers() -> int:
    if sys.platform == "darwin":
        return fast_cores()
    return max(1, usable_cpus() - RESERVED_CORES)


def _shard_arg(text: str) -> tuple[int, int]:
    index, count = (int(part) for part in text.split("/"))
    return index, count


def _selected_jobs(args, plan: Plan):
    jobs = plan.jobs(args.selection)
    return shard(jobs, *args.shard) if args.shard else jobs


def cmd_list(args) -> None:
    plan, store = Plan.load(args.plan), Store(args.runs)
    jobs = _selected_jobs(args, plan)
    done = Counter(j.experiment for j in jobs if store.done(j))
    for experiment, total in Counter(j.experiment for j in jobs).items():
        kinds = Counter(j.kind for j in jobs if j.experiment == experiment)
        detail = ", ".join(f"{n} {kind}" for kind, n in kinds.items())
        print(f"{experiment:26s} {total:5d} jobs ({detail}), {done[experiment]} done")
    print(f"{'total':26s} {len(jobs):5d} jobs, {sum(done.values())} done")


def cmd_run(args) -> None:
    from ditrl.runner import run
    plan = Plan.load(args.plan)
    shard_text = "/".join(map(str, args.shard)) if args.shard else None
    failed = run(_selected_jobs(args, plan), plan, Store(args.runs, args.resume_from),
                 args.workers, args.selection, shard_text)
    raise SystemExit(1 if failed else 0)


def cmd_export(args) -> None:
    from ditrl.export import export
    plan = Plan.load(args.plan)
    export(plan, Store(args.runs), plan.select(args.selection), args.results)


def cmd_report(args) -> None:
    from ditrl.report import build
    build(Plan.load(args.plan), args.results)


def cmd_assets(args) -> None:
    from ditrl.analysis import assets
    getattr(assets, args.action)(Plan.load(args.plan), args.results)


def cmd_golden(args) -> None:
    from ditrl.crop import golden
    plan = Plan.load(args.plan)
    if args.action == "record":
        golden.record(plan)
        return
    raise SystemExit(0 if golden.compare(plan) else 1)


def cmd_speed(args) -> None:
    from ditrl.crop import speed
    report = speed.run(Plan.load(args.plan), args.runs / "speed", args.with_golden)
    checks = report.get("golden", {})
    golden_ok = checks.get("compiled_step_identical", True)
    same = all(r["same_as_fork"] is not False for r in report["compiled"])
    raise SystemExit(0 if same and golden_ok else 1)


def cmd_batch(args) -> None:
    plan = Plan.load(args.plan)
    if args.action == "check":
        from ditrl.training.check import check
        raise SystemExit(0 if check(plan) else 1)
    if args.action == "regress":
        from ditrl.training import regress
        if args.selection == ["record"]:
            regress.record(plan)
            return
        if args.selection == ["compare"]:
            raise SystemExit(0 if regress.compare(plan) else 1)
        raise SystemExit("batch regress needs record or compare")
    if not args.selection:
        raise SystemExit("batch run needs a selection (stages and/or experiment names)")
    from ditrl.training.run import run
    workers = args.workers or _batch_workers()
    threads = args.threads or max(1, usable_cpus() // max(1, workers))
    run(plan, Store(args.runs), args.selection, args.max_agents, args.envs_per_agent, workers,
        threads)


def cmd_oracle(args) -> None:
    from ditrl.oracle.run import run
    left = run(Plan.load(args.plan), args.runs / args.command, args.workers, args.limit,
               args.shard, args.section)
    raise SystemExit(0 if left == 0 or args.limit else 3)


def cmd_selftest(args) -> None:
    from ditrl.selftest import selftest
    raise SystemExit(0 if selftest(Plan.load(args.plan)) else 1)


def main() -> None:
    parser = argparse.ArgumentParser(prog="ditrl", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, default=PLAN, help="experiment plan (YAML)")
    parser.add_argument("--runs", type=Path, default=RUNS, help="folder of the raw job results")
    parser.add_argument("--results", type=Path, default=RESULTS, help="folder of the result tables")
    commands = parser.add_subparsers(dest="command", required=True)

    for name, func, text in (("list", cmd_list, "show the jobs of a selection"),
                             ("run", cmd_run, "run the jobs of a selection"),
                             ("export", cmd_export, "write the result tables of a selection")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("selection", nargs="+", help="stages (stage1) and/or experiment names")
        sub.set_defaults(func=func)
        if name != "export":
            sub.add_argument("--shard", type=_shard_arg, metavar="I/N",
                             help="only part I of N equal parts of the job list")
        if name == "run":
            sub.add_argument("--workers", type=int,
                             default=max(1, (os.cpu_count() or 1) - RESERVED_CORES))
            sub.add_argument("--resume-from", type=Path, metavar="RUNS",
                             help="runs of an earlier round: continue their trained models")

    commands.add_parser("report", help="rebuild reports/ and the README block").set_defaults(
        func=cmd_report)
    assets = commands.add_parser("assets", help="paper figures, tables and macros")
    assets.add_argument("action", choices=["stage", "export", "check"])
    assets.set_defaults(func=cmd_assets)
    golden = commands.add_parser("golden", help="reference seasons of the crop model")
    golden.add_argument("action", choices=["record", "compare"])
    golden.add_argument("--season", choices=["compiled"], default="compiled",
                        help="compare: the season to check, the compiled daily step")
    golden.set_defaults(func=cmd_golden)
    speed = commands.add_parser("speed", help="seasons per second, fork against compiled step")
    speed.add_argument("--with-golden", action="store_true",
                       help="first record the reference seasons here and compare the step")
    speed.set_defaults(func=cmd_speed)
    batch = commands.add_parser("batch", help="DRL training in batches of agents (ditrl.training)")
    batch.add_argument("action", choices=["check", "run", "regress"])
    batch.add_argument("selection", nargs="*", help="run: stages and/or experiment names")
    batch.add_argument("--max-agents", type=int, default=256, help="agents per group at most")
    batch.add_argument("--workers", type=int,
                       help="run: processes that train groups side by side (default: one per "
                            "performance core on Apple silicon, else all cores but two)")
    batch.add_argument("--threads", type=int,
                       help="run: threads of each process (default: the cores divided among "
                            "the processes)")
    batch.add_argument("--envs-per-agent", type=int, default=1,
                       help="1 collects as stable-baselines3 does; more changed learning "
                            "with the stepwise reward")
    batch.set_defaults(func=cmd_batch)
    for name, section, text in (
            ("getoptis", "getoptis_oracle", "GET-OPTIS oracle of every year and budget"),
            ("cma", "cma_oracle", "CMA-ES oracle of every year, budget and action space")):
        oracle = commands.add_parser(name, help=text)
        oracle.add_argument("action", choices=["oracle"])
        oracle.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 1))
        oracle.add_argument("--limit", type=int, help="only the first N open cases (smoke test)")
        oracle.add_argument("--shard", type=_shard_arg, metavar="I/N",
                            help="only part I of N contiguous parts of the cases")
        oracle.set_defaults(func=cmd_oracle, section=section)

    commands.add_parser("selftest", help="does this machine run everything (macOS, Linux)"
                        ).set_defaults(func=cmd_selftest)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
