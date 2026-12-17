# Cross-check with a second crop model (WOFOST)

All DIT-RL results come from AquaCrop. This prototype tests whether the comparison between
methods depends on that one model. It takes the irrigation schedules each method produced in
AquaCrop and replays them unchanged in WOFOST 7.2 (PCSE). If WOFOST orders the schedules and the
methods as AquaCrop does, the comparison holds beyond AquaCrop. Absolute yields are not compared,
since neither model is calibrated to the sites.

The replay is open loop. The agents are not retrained in WOFOST and never see WOFOST's states, so
the check covers the schedules the methods chose. Whether an agent would adapt to a different
model is a separate question.

## Steps

```bash
# 1. schedules, AquaCrop replay, AquaCrop phenology and weather (ditrl environment)
.venv/bin/python crossmodel/export_aquacrop.py            # benchmark, benchmark_seeds, ablation_more_budgets
# 2. WOFOST replay (separate environment with PCSE)
uv venv -p 3.10 crossmodel/.venv && uv pip install -p crossmodel/.venv/bin/python pcse pandas scipy
git clone -b wofost72 https://github.com/ajwdewit/WOFOST_crop_parameters crossmodel/crop_parameters
crossmodel/.venv/bin/python crossmodel/wofost_replay.py
# 3. comparison
crossmodel/.venv/bin/python crossmodel/compare.py
```

Outputs go to `crossmodel/out/`, which git ignores. The prototype used PCSE 6.1.1 and the crop
parameters at commit fc6eda4 of the `wofost72` branch.

Step 1 checks its own reading of the schedules: replayed in AquaCrop, every schedule must give the
yield the experiment recorded. All 12,361 test seasons agree within 6e-5 t/ha. The check turned
up a cap in AquaCrop, which cuts every event of a fixed schedule to 25 mm unless `MaxIrr` is
raised. `ditrl.sites.simulate_schedule` now raises it, as the step-by-step environment already
did. Only the oracle calls that function, and the results use the published oracle values, so no
result changes.

## How WOFOST is set up

Where the two models share a concept, WOFOST gets AquaCrop's values. Where AquaCrop has no input
that WOFOST needs, the prototype uses a standard estimate.

| Input | Source |
|---|---|
| Tmin, Tmax, rain, ET0 | AquaCrop's weather files (Tunis without rain, as in the experiments) |
| Radiation | Hargreaves formula from the temperature range, capped at the clear-sky value (FAO 56) |
| Vapour pressure, wind | dew point = Tmin, 2 m/s |
| E0, ES0 | PCSE's Penman, scaled by the factor that turns PCSE's ET0 into AquaCrop's ET0 that day |
| Soil | AquaCrop's wilting point, field capacity, saturation and Ksat of the same soil class, 120 cm rootable depth |
| Initial water | Tunis at wilting point, Nebraska at 70 % of the available water, as in AquaCrop |
| Crop | WOFOST 7.2 `Grain_maize_205`. TSUMEM, TSUM1 and TSUM2 are set per year so that emergence, anthesis and maturity fall on AquaCrop's days (6, 72 and 132 days after planting) |
| Irrigation | each event on the same date, efficiency 1 |

AquaCrop's default maize develops on fixed calendar days, while WOFOST develops with temperature.
Matching the temperature sums in each year takes phenology out of the comparison, so what remains
is how the two models respond to water. `out/wofost_phenology.csv` lists WOFOST's days next to
AquaCrop's.

## Measures

For each experiment, site and budget, `compare.py` reports

- `rho_seasons`, the Spearman correlation of the two models' yields over all replayed schedules
  (Tunis has one test year, so one season per job, and Nebraska uses each job's mean over 30 years),
- `tau_methods`, Kendall's tau between the two orderings of the method means,
- `pairs_agree`, the share of method pairs in the same order in both models, counting only pairs
  that AquaCrop separates by more than 0.1 t/ha.

## First result (2026-12-17, October results of the server run)

WOFOST's emergence and anthesis fall within one day of AquaCrop's in every year of both sites,
and maturity within three days. In 9 of the 22 Tunis years WOFOST reaches the season end on day
133, one day before its maturity.

### Tunis

At 150 and 200 mm the two models agree closely, with a Spearman correlation of 0.84 to 0.87 over
all schedules and 91 to 97 % of the method pairs in the same order. The main ablation finding
carries over. At 200 mm WOFOST gives the DRL1 variants with the dense reward 0.00 to 0.13 t/ha
and every variant with the terminal reward 0.3 to 1.2 t/ha. At 400 mm the four terminal variants
without the extra observation are WOFOST's top four. At 600 mm the order turns: WOFOST gives the
dense variants 6.7 to 8.0 t/ha and those four terminal variants 5.2 to 6.4 t/ha, while AquaCrop
puts every variant between 11.4 and 13.1 t/ha.

### Nebraska

Here the models disagree. Without irrigation WOFOST transpires about a quarter less than AquaCrop
from the same rain and yields far less (1.4 against 9.2 t/ha in 2070). At 75 to 125 mm WOFOST
therefore stays at 3.5 to 6.3 t/ha, where AquaCrop gives 10.9 to 13.3 t/ha. AquaCrop separates
the methods there by 2 t/ha at most, and that order does not carry over (Kendall's tau between
-0.33 and 0.33). WOFOST needs calibrating to AquaCrop's water response at this site before the
replay can say anything about the methods.

## Limits

- WOFOST is calibrated to neither site, and the radiation is an estimate. Yield levels differ
  between the models, which is why only the orderings are compared.
- WOFOST's classic water balance has one root zone that grows with the roots, while AquaCrop
  tracks twelve soil compartments.
- The replay is open loop only. A closed-loop test would need the agents' observations from
  WOFOST, and WOFOST has no counterpart for some of them, such as AquaCrop's expansion stress
  coefficient.
