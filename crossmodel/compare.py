"""Step 3 of the cross-check: do AquaCrop and WOFOST rank the same schedules and methods alike?

Runs in either environment (pandas and scipy):
    crossmodel/.venv/bin/python crossmodel/compare.py

For each site, experiment and budget it reports
  rho_seasons  Spearman correlation of the two models' yields over all replayed schedules
               (Tunis: one test year, so one schedule per job; Nebraska: job means over 30 years)
  tau_methods  Kendall's tau between the two models' orderings of the method means
  pairs_agree  share of method pairs whose order is the same in both models, among the pairs
               that AquaCrop separates by more than 0.1 t/ha
and writes the method means of both models to out/methods.csv.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import kendalltau, spearmanr

OUT = Path(__file__).parent / "out"
SEPARATED_T_HA = 0.1


def main() -> None:
    a = pd.read_csv(OUT / "aquacrop.csv")
    w = pd.read_csv(OUT / "wofost.csv")
    d = a.merge(w, on=["experiment", "job", "year"], validate="one_to_one")
    jobs = (d.groupby(["experiment", "site", "budget_mm", "method", "job"])
            [["aquacrop_t_ha", "wofost_t_ha"]].mean().reset_index())
    methods = (jobs.groupby(["experiment", "site", "budget_mm", "method"])
               [["aquacrop_t_ha", "wofost_t_ha"]].agg(["mean", "std", "count"]))
    methods.columns = ["_".join(c) for c in methods.columns]
    methods = methods.reset_index()
    methods.to_csv(OUT / "methods.csv", index=False)

    rows = []
    for (exp, site, budget), g in jobs.groupby(["experiment", "site", "budget_mm"]):
        m = methods[(methods.experiment == exp) & (methods.site == site)
                    & (methods.budget_mm == budget)]
        pairs = [(x, y) for x, y in combinations(m.itertuples(index=False), 2)
                 if abs(x.aquacrop_t_ha_mean - y.aquacrop_t_ha_mean) > SEPARATED_T_HA]
        agree = [(x.aquacrop_t_ha_mean > y.aquacrop_t_ha_mean)
                 == (x.wofost_t_ha_mean > y.wofost_t_ha_mean) for x, y in pairs]
        rows.append({
            "experiment": exp, "site": site, "budget_mm": budget, "jobs": len(g),
            "methods": len(m),
            "rho_seasons": spearmanr(g.aquacrop_t_ha, g.wofost_t_ha).statistic,
            "tau_methods": kendalltau(m.aquacrop_t_ha_mean, m.wofost_t_ha_mean).statistic
            if len(m) > 2 else float("nan"),
            "pairs_agree": sum(agree) / len(agree) if agree else float("nan"),
            "pairs": len(agree),
            "aquacrop_range": f"{m.aquacrop_t_ha_mean.min():.2f}-{m.aquacrop_t_ha_mean.max():.2f}",
            "wofost_range": f"{m.wofost_t_ha_mean.min():.2f}-{m.wofost_t_ha_mean.max():.2f}"})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
