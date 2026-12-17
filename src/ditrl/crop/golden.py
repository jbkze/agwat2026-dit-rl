"""Reference seasons of the crop model, and the check of compiled ports against them.

`record` runs the seasons of the plan section `golden` with the pinned fork and stores the model
state after every day, the daily output tables and the final statistics. `compare` runs the same
seasons with compiled ports in place of the fork's functions and reports every value that is not
identical. Equality is exact: a port counts as correct only if every number of every day matches.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np

from ditrl.paths import REPO
from ditrl.plan import Plan
from ditrl.sites import Site
from ditrl.crop.fork import SeasonStarts

OUTPUT_TABLES = ("water_storage", "water_flux", "crop_growth", "water_stress")
FINAL_STATS = ("Dry yield (tonne/ha)", "Fresh yield (tonne/ha)", "Yield potential (tonne/ha)",
               "Seasonal irrigation (mm)", "Harvest Date (Step)")


@dataclasses.dataclass(frozen=True)
class Case:
    site: Site
    year: int
    pattern: str


def fork_commit() -> str:
    """Commit of the installed AquaCrop fork."""
    info = json.loads(importlib.metadata.distribution("aquacrop").read_text("direct_url.json"))
    return info["vcs_info"]["commit_id"]


def golden_sites(plan: Plan) -> list[tuple[Site, int]]:
    """The sites of the reference seasons with their year step."""
    sites = []
    for name, cfg in plan.raw["golden"]["sites"].items():
        cfg = dict(cfg)
        base = plan.sites[cfg.pop("from", name)]
        step = cfg.pop("year_step", 1)
        sites.append((dataclasses.replace(base, name=name, **cfg), step))
    return sites


def cases(plan: Plan) -> list[Case]:
    patterns = plan.raw["golden"]["patterns"]
    found = []
    for site, step in golden_sites(plan):
        years = sorted(set(site.train_years + site.val_years + site.test_years))[::step]
        found += [Case(site, year, pattern) for year in years for pattern in patterns]
    return found


def daily_depths(pattern: dict, year: int):
    """Depth (mm) for each day from the first decision on, as an endless generator."""
    rng = np.random.default_rng([pattern.get("seed", 0), year])
    remaining = float(pattern.get("budget", np.inf))
    day = 0
    while True:
        depth = 0.0
        if day % pattern["every"] == 0:
            choices = pattern["depths"]
            depth = float(choices[0] if len(choices) == 1 else rng.choice(choices))
            depth = min(depth, remaining)
            remaining -= depth
        yield depth
        day += 1


def _state(model) -> dict[str, np.ndarray]:
    """Every number of the model state, as float64 arrays. Copies, because the fork changes some
    state arrays in place (for example the aeration days per compartment)."""
    return {key: np.array(value, dtype=np.float64)
            for key, value in vars(model._init_cond).items() if value is not None}


def run_season(case: Case, pattern: dict, starts: SeasonStarts) -> dict[str, np.ndarray]:
    """One season driven by the pattern: state per day (first row: after the start day), the
    daily output tables and the final statistics."""
    model = starts(case.year)
    states = [_state(model)]
    depths = daily_depths(pattern, case.year)
    while not model._clock_struct.model_is_finished:
        model._param_struct.IrrMngt.depth = next(depths)
        model.run_model(num_steps=1, initialize_model=False)
        states.append(_state(model))
    days = len(states)
    season = {f"state/{key}": np.stack([s[key] for s in states]) for key in states[0]}
    for table in OUTPUT_TABLES:
        season[f"output/{table}"] = np.asarray(getattr(model._outputs, table), float)[:days]
    stats = model._outputs.final_stats
    season["final"] = np.array([float(stats[col].iloc[0]) for col in FINAL_STATS])
    return season


def run_season_compiled(case: Case, pattern: dict, starts) -> dict[str, np.ndarray]:
    """The same season through the compiled daily step (`ditrl.crop.season`), one day at a
    time, with the same records as `run_season`. `starts` is the site's `StartStates`, which keeps
    one start per year, so the seven patterns of a year also check that a start is reused
    unchanged."""
    batch = starts.batch([case.year], record_outputs=True)
    states = [batch.state_of(0)]
    depths = daily_depths(pattern, case.year)
    while not batch.finished[0]:
        batch.advance([next(depths)], days=1)
        states.append(batch.state_of(0))
    days = len(states)
    season = {f"state/{key}": np.stack([s[key] for s in states]) for key in states[0]}
    for table in OUTPUT_TABLES:
        season[f"output/{table}"] = batch.outputs[table][0, :days]
    season["final"] = batch.final[0].copy()
    return season


def run_cases(plan: Plan, ports: list[str] | None = None,
              compiled_season: bool = False) -> tuple[list[Case], list[dict], float]:
    """All reference seasons, with the fork's functions, with the compiled ports `ports`, or
    through the compiled daily step. Returns the cases, their seasons and the seconds per season."""
    patterns = plan.raw["golden"]["patterns"]
    chosen = cases(plan)
    if ports:
        from ditrl.crop.fork import use_compiled
        context = use_compiled(ports)
    else:
        context = contextlib.nullcontext()
    simulate = run_season_compiled if compiled_season else run_season
    if compiled_season:
        from ditrl.crop.season import StartStates
        make_starts = StartStates
    else:
        make_starts = SeasonStarts
    with context:
        starts: dict = {}  # new starts per site: the start day also runs with the ports

        def run(case: Case) -> dict[str, np.ndarray]:
            if case.site.name not in starts:
                starts[case.site.name] = make_starts(case.site)
            return simulate(case, patterns[case.pattern], starts[case.site.name])

        run(chosen[0])  # warm-up: compiles the ports and builds the first template
        t0 = time.perf_counter()
        seasons = [run(case) for case in chosen]
        seconds = (time.perf_counter() - t0) / len(chosen)
    return chosen, seasons, seconds


def digest(season: dict[str, np.ndarray]) -> str:
    """Checksum over every number of a season, in a fixed order of the fields."""
    h = hashlib.sha256()
    for key in sorted(season):
        h.update(key.encode())
        h.update(np.ascontiguousarray(season[key]).tobytes())
    return h.hexdigest()


def _label(case: Case) -> str:
    return f"{case.site.name},{case.year},{case.pattern}"


def record(plan: Plan) -> int:
    """Record the reference seasons with the fork. Returns how many of them differ from the
    digest that was there before (0 when there was none)."""
    cfg = plan.raw["golden"]
    chosen, seasons, seconds = run_cases(plan)
    fields = sorted({key for s in seasons for key in s})
    longest = max(len(s["state/dap"]) for s in seasons)
    arrays = {}
    for key in fields:
        if key == "final":
            arrays[key] = np.stack([s[key] for s in seasons])
            continue
        shape = seasons[0][key].shape[1:]
        padded = np.full((len(seasons), longest, *shape), np.nan)
        for i, s in enumerate(seasons):
            padded[i, :len(s[key])] = s[key]
        arrays[key] = padded
    arrays["days"] = np.array([len(s["state/dap"]) for s in seasons])
    arrays["cases"] = np.array([_label(c) for c in chosen])
    arrays["fork_commit"] = np.array(fork_commit())
    path = REPO / cfg["file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)

    lines = ["site,year,pattern,sha256"]
    lines += [f"{_label(case)},{digest(season)}" for case, season in zip(chosen, seasons)]
    digest_path = REPO / cfg["digest"]
    old = digest_path.read_text().splitlines() if digest_path.exists() else None
    digest_path.write_text("\n".join(lines) + "\n")
    print(f"{len(seasons)} seasons, {seconds * 1000:.1f} ms per season, written to {path.name} "
          f"({path.stat().st_size / 1e6:.1f} MB) and {digest_path.name}")
    changed = 0
    if old is not None and old != lines:
        changed = sum(a != b for a, b in zip(old[1:], lines[1:])) + abs(len(old) - len(lines))
        print(f"WARNING: {changed} seasons differ from the digest in git: the fork, the platform or "
              "the plan produce different reference seasons than before")
    return changed


def load_reference(plan: Plan) -> tuple[dict[str, np.ndarray], Path]:
    path = REPO / plan.raw["golden"]["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `ditrl golden record` first")
    with np.load(path) as data:
        reference = {key: data[key] for key in data.files}
    if str(reference["fork_commit"]) != fork_commit():
        raise RuntimeError(f"reference recorded with fork {reference['fork_commit']}, "
                           f"installed is {fork_commit()}")
    return reference, path


def compare(plan: Plan, ports: list[str], compiled_season: bool = False) -> bool:
    """True if every season with the ports, or through the compiled daily step, equals the
    reference in every number."""
    reference, _ = load_reference(plan)
    chosen, seasons, seconds = run_cases(plan, ports, compiled_season)
    labels = list(reference["cases"])
    recorded = [k for k in reference if k == "final" or k.startswith(("state/", "output/"))]
    mismatched, shown = 0, 0
    for case, season in zip(chosen, seasons):
        i = labels.index(_label(case))
        days = int(reference["days"][i])
        diffs = [(key, "missing") for key in recorded if key not in season]
        for key, values in season.items():
            ref = reference[key][i] if key == "final" else reference[key][i, :days]
            if ref.shape != values.shape:
                diffs.append((key, f"shape {values.shape} instead of {ref.shape}"))
            elif not np.array_equal(ref, values, equal_nan=True):
                bad = np.argwhere(~((ref == values) | (np.isnan(ref) & np.isnan(values))))[0]
                where = f"day {bad[0]}" if key != "final" else f"column {FINAL_STATS[bad[0]]}"
                diffs.append((key, f"{where}: {values[tuple(bad)]!r} instead of {ref[tuple(bad)]!r}"))
        if diffs:
            mismatched += 1
            if shown < 10:
                shown += 1
                print(f"{_label(case)}: {len(diffs)} fields differ, first: {diffs[0][0]} {diffs[0][1]}")
    total = len(chosen)
    what = "compiled daily step" if compiled_season else f"ports {', '.join(ports)}"
    print(f"{what}: {total - mismatched} of {total} seasons identical, "
          f"{seconds * 1000:.1f} ms per season")
    return mismatched == 0
