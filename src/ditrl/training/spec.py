"""What an irrigation environment is, shared by `IrrigationEnv` and `BatchEnv`.

DRL1, DRL2 and the ablation cells differ only in their `EnvSpec`: what the agent observes, which
depths it may choose, how often it decides, how the seasonal budget is enforced, and how it is
rewarded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ditrl.sites import Site

BUDGET_TOLERANCE_MM = 1e-9  # rounding slack when comparing a depth with the remaining budget
CONSTRAINTS = ("mask", "clip", "reject", "penalty")
REWARDS = ("dense", "terminal", "profit")


@dataclass(frozen=True)
class EnvSpec:
    site: Site
    budget: float | None                  # seasonal limit in mm; None: unlimited
    years: list[int]                      # each season draws one of these years
    observation: str | list[str]          # set name or feature names, see observations.py
    interval: int                         # days between decisions
    constraint: str                       # see CONSTRAINTS and config/plan.yaml
    reward: str                           # see REWARDS
    depths: list[float] | None = None     # discrete action set in mm, or ...
    max_depth: float | None = None        # ... a continuous action 0..max_depth mm (rules: neither)
    penalty: float = 0.0                  # subtracted from the reward of a rejected step
    prices: dict = field(default_factory=dict)
    noise: dict = field(default_factory=dict)   # feature -> relative sd of observation noise
    scale: dict | None = None             # {"mean": [...], "std": [...]}: fixed normalization

    def __post_init__(self):
        if self.constraint not in CONSTRAINTS or self.reward not in REWARDS:
            raise ValueError(f"unknown constraint {self.constraint!r} or reward {self.reward!r}")
        if self.depths is not None and self.max_depth is not None:
            raise ValueError("set depths (discrete) or max_depth (continuous), not both")
        if self.constraint == "mask" and self.depths is None:
            raise ValueError("an action mask needs a discrete action set (depths)")


def profit(result: dict, prices: dict) -> float:
    """Net profit in USD per hectare at fixed prices (Kelly et al. 2024)."""
    return (prices["crop_usd_per_t"] * result["yield_t_ha"]
            - prices["irrigation_usd_per_mm"] * result["irrigation_mm"]
            - prices["fixed_usd_per_ha"])
