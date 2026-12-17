"""Step 2 of the cross-check: replay every exported irrigation schedule in WOFOST 7.2.

Run with the separate PCSE environment (crossmodel/.venv), after export_aquacrop.py:
    crossmodel/.venv/bin/python crossmodel/wofost_replay.py

WOFOST gets the same problem as AquaCrop wherever the two models share a concept, and documented
stand-ins where AquaCrop has no input that WOFOST needs (see README.md):
  weather    AquaCrop's Tmin, Tmax, rain and ET0. Radiation from the Hargreaves temperature
             formula, at most the clear-sky value, vapour pressure from Tmin, wind 2 m/s. E0 and
             ES0 from PCSE's Penman, scaled by the same factor that makes PCSE's ET0 equal
             AquaCrop's ET0 on that day.
  soil       AquaCrop's wilting point, field capacity, saturation and Ksat of the same soil class,
             rootable depth 120 cm as AquaCrop's soil profile.
  start      the same initial water content: Tunis at wilting point, Nebraska at 70 % of the
             available water.
  crop       WOFOST 7.2 grain maize Grain_maize_205 (Mediterranean), with TSUMEM, TSUM1 and TSUM2
             set per year so that emergence, anthesis and maturity fall on AquaCrop's days
             (AquaCrop's maize uses fixed calendar days); maximum rooting depth 120 cm.
  irrigation every event of the schedule on the same date, efficiency 1.

Writes crossmodel/out/wofost.csv (one row per season) and crossmodel/out/wofost_phenology.csv.
"""

from __future__ import annotations

import datetime as dt
import math
from functools import cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from pcse.base import ParameterProvider, WeatherDataContainer, WeatherDataProvider
from pcse.input import WOFOST72SiteDataProvider, YAMLCropDataProvider
from pcse.models import Wofost72_WLP_CWB
from pcse.util import Afgen, reference_ET

HERE = Path(__file__).parent
OUT = HERE / "out"
CROP_PARAMETERS = HERE / "crop_parameters"     # ajwdewit/WOFOST_crop_parameters, branch wofost72
VARIETY = "Grain_maize_205"
ROOTING_DEPTH_CM = 120.0                        # AquaCrop soil profile 1.2 m

# Location of the weather series. Tunis: AquaCrop-OSPy's example file; Nebraska: Kelly et al.
# (2024), southwest Nebraska. Hargreaves coefficient 0.19 near the coast, 0.16 inland (FAO 56).
SITES = {
    "tunis": {"lat": 36.8, "lon": 10.2, "elev": 10.0, "krs": 0.19, "planting": "05-01",
              "season_end": "09-11", "initial_taw_fraction": 0.0,
              "soil": {"SMW": 0.06, "SMFCF": 0.13, "SM0": 0.36, "ksat_mm": 3000.0}},
    "nebraska": {"lat": 40.5, "lon": -101.7, "elev": 1000.0, "krs": 0.16, "planting": "05-01",
                 "season_end": "12-31", "initial_taw_fraction": 0.7,
                 "soil": {"SMW": 0.23, "SMFCF": 0.44, "SM0": 0.52, "ksat_mm": 150.0}},
}


# --- weather -----------------------------------------------------------------------------------
def extraterrestrial_radiation(day: dt.date, lat: float) -> float:
    """Ra in MJ m-2 d-1 (FAO 56, eq. 21)."""
    j = day.timetuple().tm_yday
    phi = math.radians(lat)
    dr = 1 + 0.033 * math.cos(2 * math.pi * j / 365)
    delta = 0.409 * math.sin(2 * math.pi * j / 365 - 1.39)
    ws = math.acos(max(-1.0, min(1.0, -math.tan(phi) * math.tan(delta))))
    return (24 * 60 / math.pi * 0.0820 * dr
            * (ws * math.sin(phi) * math.sin(delta) + math.cos(phi) * math.cos(delta) * math.sin(ws)))


class AquaCropWeather(WeatherDataProvider):
    """The daily weather AquaCrop used, completed with stand-ins for what it lacks."""

    def __init__(self, site: str):
        super().__init__()
        cfg = SITES[site]
        self.latitude, self.longitude, self.elevation = cfg["lat"], cfg["lon"], cfg["elev"]
        self.angstA, self.angstB = 0.25, 0.50
        w = pd.read_csv(OUT / f"weather_{site}.csv", parse_dates=["Date"])
        for r in w.itertuples(index=False):
            day = r.Date.date()
            tmin, tmax = float(min(r.MinTemp, r.MaxTemp)), float(max(r.MinTemp, r.MaxTemp))
            ra = extraterrestrial_radiation(day, cfg["lat"])
            clear_sky = (0.75 + 2e-5 * cfg["elev"]) * ra                         # FAO 56, eq. 37
            irrad = min(cfg["krs"] * math.sqrt(max(tmax - tmin, 0.0)) * ra, clear_sky) * 1e6
            vap = 6.108 * math.exp(17.27 * tmin / (tmin + 237.3))                 # hPa
            wind = 2.0
            e0, es0, et0 = reference_ET(day, cfg["lat"], cfg["elev"], tmin, tmax, irrad, vap, wind,
                                        self.angstA, self.angstB)                  # mm d-1
            target = max(float(r.ReferenceET), 0.0)
            scale = target / et0 if et0 > 0 else 1.0
            wdc = WeatherDataContainer(
                LAT=cfg["lat"], LON=cfg["lon"], ELEV=cfg["elev"], DAY=day, IRRAD=irrad,
                TMIN=tmin, TMAX=tmax, VAP=vap, WIND=wind, RAIN=float(r.Precipitation) / 10.0,
                E0=e0 * scale / 10.0, ES0=es0 * scale / 10.0, ET0=target / 10.0)
            self._store_WeatherDataContainer(wdc, day)


@cache
def weather(site: str) -> AquaCropWeather:
    return AquaCropWeather(site)


# --- parameters --------------------------------------------------------------------------------
def soil_parameters(site: str) -> dict:
    s = SITES[site]["soil"]
    ksat_cm = s["ksat_mm"] / 10.0
    return {"SMW": s["SMW"], "SMFCF": s["SMFCF"], "SM0": s["SM0"], "CRAIRC": 0.06,
            "SOPE": ksat_cm, "KSUB": ksat_cm, "RDMSOL": ROOTING_DEPTH_CM}


def site_parameters(site: str):
    s = SITES[site]["soil"]
    wav = SITES[site]["initial_taw_fraction"] * (s["SMFCF"] - s["SMW"]) * ROOTING_DEPTH_CM
    return WOFOST72SiteDataProvider(WAV=wav, SMLIM=s["SMFCF"], IFUNRN=0, NOTINF=0.0,
                                    SSMAX=0.0, SSI=0.0)


@cache
def crop_data() -> YAMLCropDataProvider:
    crop = YAMLCropDataProvider(model=Wofost72_WLP_CWB, fpath=str(CROP_PARAMETERS))
    crop.set_active_crop("maize", VARIETY)
    return crop


@cache
def phenology_parameters(site: str, year: int) -> dict:
    """TSUMEM, TSUM1 and TSUM2 that put WOFOST's emergence, anthesis and maturity on AquaCrop's
    days in this year. AquaCrop's maize runs on calendar days (the same days every year), while
    WOFOST develops with temperature; matching each year removes phenology as a difference
    between the models, so the check is about the response to water."""
    p = crop_data()
    dtsm = Afgen(p["DTSMTB"])
    pheno = pd.read_csv(OUT / "phenology.csv")
    r = pheno[(pheno.site == site) & (pheno.year == year)].iloc[0]
    w = pd.read_csv(OUT / f"weather_{site}.csv", parse_dates=["Date"]).set_index("Date")
    start = pd.Timestamp(f"{year}-{SITES[site]['planting']}")
    t = ((w.MinTemp + w.MaxTemp) / 2)[start:start + pd.Timedelta(days=int(r.maturity_dap))]
    t = t.to_numpy()
    eff = np.clip(t - p["TBASEM"], 0.0, p["TEFFMX"] - p["TBASEM"])
    dev = np.array([dtsm(x) for x in t])
    return {"TSUMEM": float(eff[: r.emergence_dap].sum()),
            "TSUM1": float(dev[r.emergence_dap: r.anthesis_dap].sum()),
            "TSUM2": float(dev[r.anthesis_dap: r.maturity_dap].sum())}


def parameters(site: str, year: int) -> ParameterProvider:
    params = ParameterProvider(cropdata=crop_data(), soildata=soil_parameters(site),
                               sitedata=site_parameters(site))
    for name, value in phenology_parameters(site, year).items():
        params.set_override(name, value)
    params.set_override("RDMCR", ROOTING_DEPTH_CM)
    return params


# --- one season --------------------------------------------------------------------------------
def agromanagement(site: str, year: int, events: list[tuple[int, float]]) -> list:
    cfg = SITES[site]
    planting = dt.date.fromisoformat(f"{year}-{cfg['planting']}")
    end = dt.date.fromisoformat(f"{year}-{cfg['season_end']}")
    table = {}
    for dap, mm in events:
        day = planting + dt.timedelta(days=int(dap))
        table[day] = table.get(day, 0.0) + mm / 10.0
    timed = None
    if table:
        timed = [{"event_signal": "irrigate", "name": "schedule", "comment": "replayed",
                  "events_table": [{d: {"amount": a, "efficiency": 1.0}}
                                   for d, a in sorted(table.items())]}]
    return [{planting: {
        "CropCalendar": {"crop_name": "maize", "variety_name": VARIETY,
                         "crop_start_date": planting, "crop_start_type": "sowing",
                         "crop_end_date": end, "crop_end_type": "earliest",
                         "max_duration": (end - planting).days + 1},
        "TimedEvents": timed, "StateEvents": None}}]


def run_season(args) -> dict:
    key, site, year, events = args
    model = Wofost72_WLP_CWB(parameters(site, year), weather(site),
                             agromanagement(site, year, events))
    model.run_till_terminate()
    s = model.get_summary_output()[0]
    planting = dt.date.fromisoformat(f"{year}-{SITES[site]['planting']}")
    day = lambda d: (d - planting).days if d else None  # noqa: E731
    return {**key, "wofost_t_ha": (s["TWSO"] or 0.0) / 1000.0,
            "wofost_biomass_t_ha": (s["TAGP"] or 0.0) / 1000.0,
            "wofost_irrigation_mm": sum(mm for _, mm in events),
            "emergence_dap": day(s["DOE"]), "anthesis_dap": day(s["DOA"]),
            "maturity_dap": day(s["DOM"]), "harvest_dap": day(s["DOH"])}


def main() -> None:
    seasons = pd.read_csv(OUT / "aquacrop.csv")
    events = pd.read_csv(OUT / "schedules.csv")
    by_season = {k: list(zip(g.dap, g.applied_mm))
                 for k, g in events.groupby(["experiment", "job", "year"])}
    tasks = [({"experiment": s.experiment, "job": s.job, "year": int(s.year)}, s.site, int(s.year),
              by_season.get((s.experiment, s.job, s.year), []))
             for s in seasons.itertuples(index=False)]
    with Pool() as pool:
        rows = pool.map(run_season, tasks, chunksize=20)
    pd.DataFrame(rows).to_csv(OUT / "wofost.csv", index=False)
    # crop calendar check: WOFOST without water stress (30 mm every 3 days) vs AquaCrop
    pheno = pd.read_csv(OUT / "phenology.csv")
    wet = [(d, 30.0) for d in range(0, 200, 3)]
    check = [run_season(({"site": r.site, "year": int(r.year)}, r.site, int(r.year), wet))
             for r in pheno.itertuples(index=False)]
    pd.DataFrame(check).merge(pheno, on=["site", "year"], suffixes=("_wofost", "_aquacrop")) \
        .to_csv(OUT / "wofost_phenology.csv", index=False)
    print(f"{len(rows)} seasons replayed in WOFOST")


if __name__ == "__main__":
    main()
