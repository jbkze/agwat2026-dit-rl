"""Does BatchEnv behave exactly like IrrigationEnv? Both get the same random decisions in the same
seasons, and every observation, reward and done flag must be identical.

    ditrl batch check
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ditrl.crop.season import StartStates
from ditrl.plan import Plan
from ditrl.training.batch_env import BatchEnv
from ditrl.training.env import IrrigationEnv
from ditrl.training.observations import resolve, width
from ditrl.training.spec import EnvSpec

DEPTHS = [0, 1, 2, 3, 5, 8, 13, 21, 34]
# (site, observation, constraint, reward, budget, interval, continuous, scaled)
CASES = [
    ("tunis", "DRL1", "mask", "dense", 300.0, 5, False, False),
    ("tunis", "DRL1", "reject", "terminal", 150.0, 5, False, False),
    ("tunis", "KELLY", "penalty", "dense", 200.0, 5, False, True),
    ("tunis", "DRL1", "clip", "terminal", 400.0, 5, True, True),
    ("nebraska", "DRL1", "mask", "dense", 75.0, 5, False, False),
    ("nebraska", "KELLY", "clip", "profit", 100.0, 1, True, True),
    ("nebraska", "DRL1_FORECAST", "mask", "dense", 125.0, 5, False, False),
    ("nebraska", "KELLY", "penalty", "terminal", 75.0, 1, False, False),
]


def check(plan: Plan, seasons_per_case: int = 6, seed: int = 0) -> bool:
    """Prints one line per case; True if every case is identical."""
    rng = np.random.default_rng(seed)
    ok = True
    starts = {}
    for site_name, obs_set, constraint, reward, budget, interval, continuous, scaled in CASES:
        site = plan.sites[site_name]
        years = site.train_years[:seasons_per_case]
        depths = None if continuous else DEPTHS
        max_depth = 25.0 if continuous else None
        features = resolve(obs_set)
        spec = EnvSpec(site=site, budget=budget, years=years, observation=obs_set,
                       interval=interval, constraint=constraint, reward=reward, depths=depths,
                       max_depth=max_depth, penalty=1.0, prices=plan.prices)
        scale = None
        if scaled:
            n_obs = width(features)
            mean = rng.normal(size=n_obs) * 10
            std = rng.uniform(0.5, 50, size=n_obs)
            scale = (mean, std)
            spec = replace(spec, scale={"mean": mean.tolist(), "std": std.tolist()})
        starts.setdefault(site_name, StartStates(site))
        benv = BatchEnv(starts[site_name], features, interval, [budget] * len(years),
                        [constraint] * len(years), [reward] * len(years), [[y] for y in years],
                        depths=depths, max_depth=max_depth, penalties=[1.0] * len(years),
                        scale=[scale] * len(years) if scale else None, prices=plan.prices,
                        auto_reset=False)
        bobs = benv.reset(years=years)
        refs = [IrrigationEnv(spec) for _ in years]
        bad = 0
        for b, year in enumerate(years):
            obs, _ = refs[b].reset(options={"year": year})
            if not np.array_equal(obs, bobs[b]):
                bad += 1
        steps = 0
        while not benv.finished.all():
            if continuous:
                actions = rng.uniform(-1.3, 1.3, size=(len(years), 1)).astype(np.float32)
            else:
                masks = benv.action_masks()
                if constraint == "mask":
                    actions = np.array([rng.choice(np.flatnonzero(m)) for m in masks])
                else:
                    actions = rng.integers(0, len(DEPTHS), size=len(years))
            running = ~benv.finished.copy()
            bobs, brew, bdone, _ = benv.step(actions)
            for b in np.flatnonzero(running):
                obs, rew, done, _, _ = refs[b].step(actions[b])
                if not (np.array_equal(obs, bobs[b]) and rew == brew[b] and done == bdone[b]):
                    if bad < 5:
                        print(f"  {site_name} {obs_set} {constraint} {reward} season {b} step "
                              f"{steps}: reward {brew[b]!r} vs {rew!r}, done {bdone[b]} vs "
                              f"{done}, obs equal {np.array_equal(obs, bobs[b])}")
                    bad += 1
            steps += 1
        verdict = "identical" if bad == 0 else f"{bad} differences"
        print(f"{site_name:9s} {obs_set:14s} {constraint:8s} {reward:9s} {budget:5.0f} mm, "
              f"interval {interval}, {'continuous' if continuous else 'discrete'}"
              f"{', scaled' if scaled else ''}: {verdict}")
        ok &= bad == 0
    return ok
