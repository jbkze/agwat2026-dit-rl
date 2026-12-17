"""The settings of an oracle's plan section (getoptis_oracle, cma_oracle), read in one place."""

from __future__ import annotations

from dataclasses import dataclass

from ditrl.plan import Plan
from ditrl.sites import Site, inclusive_range

ORACLES = {   # plan section: the module of its search, the plan key of the search's settings
    "getoptis_oracle": ("ditrl.oracle.getoptis", "settings"),
    "cma_oracle": ("ditrl.oracle.cma", "cma"),
}


@dataclass(frozen=True)
class Context:
    """The weather of a site over some years, with or without rain."""

    site: Site
    rain: bool
    years: list[int]
    demand_mm: float     # water of the full_irrigation rule, the base of the share budgets
    season_days: int     # days in which irrigation events may fall


@dataclass(frozen=True)
class Rounds:
    """Rounds of `size` runs per case until the best value has risen by at most
    `converged_within` t/ha in the last round, at most `max` runs."""

    size: int
    max: int
    converged_within: float


@dataclass(frozen=True)
class OracleSettings:
    section: str
    contexts: dict[str, Context]
    demand_shares: list[float]
    fixed_budgets: bool        # also every non-zero budget of the site (`fixed_budgets: site`)
    actions: dict[str, dict]   # action spaces by name; {} is the free schedule of the search
    max_irr: float             # largest single event of the crop model (mm)
    rounds: Rounds
    state_cache: int           # season states kept per case for an action space with decisions
    search: dict               # the settings of the search (ORACLES names their plan key)

    @classmethod
    def from_plan(cls, plan: Plan, section: str) -> OracleSettings:
        cfg = plan.raw[section]
        contexts = {}
        for name, ctx in cfg["contexts"].items():
            site = plan.sites[ctx["site"]]
            contexts[name] = Context(site, ctx.get("rain", site.rain),
                                     inclusive_range(ctx["years"]), cfg["demand_mm"][name],
                                     cfg["season_days"][name])
        runs = cfg["runs"]
        return cls(section, contexts, cfg["demand_shares"], cfg.get("fixed_budgets") == "site",
                   cfg["actions"], cfg["max_irr"],
                   Rounds(runs["round"], runs["max"], runs["converged_within"]),
                   cfg["state_cache"], cfg[ORACLES[section][1]])
