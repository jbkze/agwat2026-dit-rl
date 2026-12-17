"""The GET-OPTIS oracle (plan section `getoptis_oracle`): the runs of a round go side by side
through `ditrl.getoptis.run_many`, with the plan's settings and the case's budget and season."""

from __future__ import annotations

from dataclasses import replace

from ditrl.getoptis import MatlabRandom, Settings, run_many
from ditrl.oracle.run import Run
from ditrl.oracle.settings import OracleSettings

# GET-OPTIS rescales every schedule to the budget, so the best one is written rounded to 6
# decimals and not checked against the budget.
STRICT_BUDGET = False


def search(model, case: dict, settings: OracleSettings, seeds: list[int]) -> list[Run]:
    """One GET-OPTIS run per seed."""
    st = replace(Settings(), watervol_mm=case["budget_mm"],
                 season=settings.contexts[case["context"]].season_days, **settings.search)
    results = run_many(model, [st] * len(seeds), [MatlabRandom(s) for s in seeds])
    return [Run(r.best_value, r.best_calendar / st.multi, r.evaluations) for r in results]
