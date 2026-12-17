"""The sites of the plan: weather source, soil, crop, season and the years of each split."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Site:
    name: str
    weather: str
    rain: bool
    soil: str
    crop: str
    planting_date: str
    season_end: str
    initial_water_content: dict
    train_years: list[int]
    val_years: list[int]
    test_years: list[int]
    budgets: list[float]

    @classmethod
    def from_config(cls, name: str, cfg: dict) -> Site:
        years = {k: inclusive_range(cfg[k]) for k in ("train_years", "val_years", "test_years")}
        return cls(name=name, **{**cfg, **years})

    def years(self, split: str) -> list[int]:
        """Years of a split: train, val, test, or train_val."""
        if split == "train_val":
            return self.train_years + self.val_years
        return getattr(self, f"{split}_years")


def inclusive_range(bounds: list[int]) -> list[int]:
    """The inclusive range [first, last] of the config (years or seeds) as a list."""
    first, last = bounds
    return list(range(first, last + 1))
