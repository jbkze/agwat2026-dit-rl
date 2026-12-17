"""Step 1 of the WOFOST cross-check, run with the ditrl environment (.venv of the repository).

Writes to crossmodel/out/:
  schedules.csv    one row per irrigation event of every recorded test season (job, year, day, mm)
  aquacrop.csv     the AquaCrop yield of every season, replayed from that schedule, next to the
                   yield the experiment recorded (they must agree, or the schedule is read wrong)
  phenology.csv    AquaCrop's dates of emergence, flowering and maturity per site and year under
                   full irrigation, used to give WOFOST the same crop calendar
  weather_<site>.csv  the daily weather AquaCrop used (rain already removed in Tunis)

Usage: .venv/bin/python crossmodel/export_aquacrop.py [experiment ...]
       .venv/bin/python crossmodel/export_aquacrop.py phenology   (only phenology.csv)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ditrl.paths import PLAN, REPO
from ditrl.plan import Plan
from ditrl.crop.fork import load_weather, new_model, simulate_schedule
from aquacrop import IrrigationManagement  # noqa: I001  (after ditrl, which prepares the import)

OUT = Path(__file__).parent / "out"
DEFAULT_EXPERIMENTS = ["benchmark", "benchmark_seeds", "ablation_more_budgets"]
KEYS = ["job", "method", "site", "budget_mm", "seed", "year"]


def season_days(site, year: int) -> int:
    start = pd.Timestamp(f"{year}/{site.planting_date}")
    end = pd.Timestamp(f"{year}/{site.season_end}")
    return (end - start).days + 1


def schedules(experiments: list[str]) -> pd.DataFrame:
    """Applied depths of every recorded decision. A decision taken at `dap` = d is applied on day
    d of the season (day 0 = planting), as in IrrigationEnv.step_mm."""
    frames = []
    for exp in experiments:
        d = pd.read_csv(REPO / "results" / exp / "decisions.csv.gz",
                        usecols=KEYS[:-1] + ["kind", "year", "dap", "applied_mm"])
        frames.append(d.assign(experiment=exp))
    d = pd.concat(frames)
    return d[d.applied_mm > 0]


def recorded_yields(experiments: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(REPO / "results" / exp / "seasons.csv").assign(experiment=exp)
              for exp in experiments]
    s = pd.concat(frames)
    s = s[s.split == "test"]
    return s[["experiment", "kind"] + KEYS + ["yield_t_ha", "irrigation_mm", "crop_dead"]]


def replay(plan: Plan, events: pd.DataFrame, seasons: pd.DataFrame) -> pd.DataFrame:
    rows = []
    by_season = {k: g for k, g in events.groupby(["experiment", "job", "year"])}
    for i, s in enumerate(seasons.itertuples(index=False)):
        site = plan.sites[s.site]
        depths = np.zeros(season_days(site, s.year))
        g = by_season.get((s.experiment, s.job, s.year))
        if g is not None:
            np.add.at(depths, g.dap.to_numpy(int), g.applied_mm.to_numpy(float))
        r = simulate_schedule(site, s.year, depths)
        rows.append({"experiment": s.experiment, "job": s.job, "year": s.year,
                     "aquacrop_t_ha": r["yield_t_ha"], "replay_irrigation_mm": r["irrigation_mm"],
                     "replay_crop_dead": r["crop_dead"]})
        if i % 500 == 0:
            print(f"  replayed {i}/{len(seasons)}", flush=True)
    return seasons.merge(pd.DataFrame(rows), on=["experiment", "job", "year"])


def phenology(plan: Plan) -> pd.DataFrame:
    """AquaCrop's days of emergence, mid-flowering and maturity under full irrigation (no water
    stress) for every year a WOFOST run may need, in days after planting. AquaCrop converts its
    crop calendar to calendar days for each season (the *CD attributes; the default maize already
    runs on calendar days). Mid-flowering (HIstart + half the flowering period) corresponds to
    WOFOST's anthesis, DVS 1."""
    rows = []
    for name, site in plan.sites.items():
        years = sorted(set(site.train_years + site.val_years + site.test_years))
        for year in years:
            irrigation = IrrigationManagement(irrigation_method=4)  # net irrigation, no stress
            model = new_model(site, year, irrigation)
            model.run_model(till_termination=True)
            crop = model._param_struct.Seasonal_Crop_List[0]
            rows.append({"site": name, "year": year, "calendar_type": int(crop.CalendarType),
                         "emergence_dap": int(round(crop.EmergenceCD)),
                         "anthesis_dap": int(round(crop.HIstartCD + crop.FloweringCD / 2)),
                         "maturity_dap": int(round(crop.MaturityCD)),
                         "full_irrigation_t_ha": float(
                             model._outputs.final_stats["Dry yield (tonne/ha)"].iloc[0])})
    return pd.DataFrame(rows)


def main(experiments: list[str]) -> None:
    OUT.mkdir(exist_ok=True)
    plan = Plan.load(PLAN)
    for name, site in plan.sites.items():
        load_weather(site.weather, site.rain).to_csv(OUT / f"weather_{name}.csv", index=False)
    events = schedules(experiments)
    events.to_csv(OUT / "schedules.csv", index=False)
    seasons = recorded_yields(experiments)
    print(f"{len(seasons)} test seasons, {len(events)} irrigation events")
    replayed = replay(plan, events, seasons)
    replayed.to_csv(OUT / "aquacrop.csv", index=False)
    diff = (replayed.aquacrop_t_ha - replayed.yield_t_ha).abs()
    print(f"replay vs recorded yield: max |diff| {diff.max():.2e} t/ha, "
          f"{int((diff > 1e-6).sum())} seasons differ by more than 1e-6")
    phenology(plan).to_csv(OUT / "phenology.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["phenology"]:
        phenology(Plan.load(PLAN)).to_csv(OUT / "phenology.csv", index=False)
    else:
        main(sys.argv[1:] or DEFAULT_EXPERIMENTS)
