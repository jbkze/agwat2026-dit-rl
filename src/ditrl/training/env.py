"""One gymnasium environment for every DRL variant and every rule, on the AquaCrop fork.

The variants differ only in their `EnvSpec` (ditrl.training.spec). A decision step applies the
chosen depth on the first day, then runs the model for the rest of the decision interval without
irrigation. The episode ends when AquaCrop reports the season as finished (maturity, crop death or
the configured season end).
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ditrl.crop.fork import season_result, season_starts
from ditrl.training import observations
from ditrl.training.spec import BUDGET_TOLERANCE_MM, EnvSpec, profit


class IrrigationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, spec: EnvSpec):
        self.spec_ = spec
        self.budget = math.inf if spec.budget is None else float(spec.budget)
        self.features = observations.resolve(spec.observation)
        self.starts = season_starts(spec.site)
        n_obs = observations.width(self.features)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)
        if spec.depths is not None:
            self.action_space = spaces.Discrete(len(spec.depths))
        elif spec.max_depth is not None:
            # Scaled action in [-1, 1], mapped linearly to 0..max_depth. This matches RLlib's
            # default `normalize_actions`, which Kelly et al. used: an untrained policy (mean 0)
            # proposes half the maximum depth instead of 0 mm.
            self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.model = None
        self.used = 0.0
        self.decisions: list[dict] = []   # one record per decision, read by the evaluation

    # --- state read by the observation features and the rules -----------------------------------
    @property
    def state(self):
        return self.model._init_cond

    @property
    def remaining(self) -> float:
        return self.budget - self.used

    @property
    def done(self) -> bool:
        return bool(self.model._clock_struct.model_is_finished)

    # --- gymnasium API --------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.year = (options or {}).get("year") or int(self.np_random.choice(self.spec_.years))
        self.model = self.starts(self.year)
        self.used = 0.0
        self.decisions = []
        return self._observe(), {}

    def action_masks(self) -> np.ndarray:
        """True for every depth that fits into the remaining budget; 0 mm always fits.
        MaskablePPO gives the other depths probability 0, in sampling and in the update."""
        return np.array([d <= self.remaining + BUDGET_TOLERANCE_MM for d in self.spec_.depths])

    def step(self, action):
        proposed = self._depth(action)
        infeasible = proposed > self.remaining + BUDGET_TOLERANCE_MM
        if infeasible and self.spec_.constraint == "mask":
            # Masks keep this from happening; without them DRL1 would silently become "clip".
            raise RuntimeError(f"masked depth {proposed} mm proposed with {self.remaining} mm left")
        rejected = infeasible and self.spec_.constraint in ("reject", "penalty")
        self.step_mm(0.0 if rejected else proposed)
        reward = self._reward()
        if rejected and self.spec_.constraint == "penalty":
            reward -= self.spec_.penalty
        self.decisions[-1].update(proposed_mm=proposed, step_reward=reward)
        info = season_result(self.model) if self.done else {}
        return self._observe(), reward, self.done, False, info

    def step_mm(self, depth: float) -> float:
        """Apply `depth` mm, cut to the remaining budget, and simulate one decision interval.
        The rules call this directly. Returns the depth actually applied."""
        applied = float(np.clip(depth, 0.0, max(self.remaining, 0.0)))
        self.decisions.append({"dap": int(self.state.dap), "remaining_mm": self.remaining,
                               "applied_mm": applied})
        self.used += applied
        self.model._param_struct.IrrMngt.depth = applied
        self.model.run_model(num_steps=1, initialize_model=False)
        self.model._param_struct.IrrMngt.depth = 0.0
        if not self.done and self.spec_.interval > 1:
            self.model.run_model(num_steps=self.spec_.interval - 1, initialize_model=False)
        return applied

    # --- helpers --------------------------------------------------------------------------------
    def _depth(self, action) -> float:
        if self.spec_.depths is not None:
            return float(self.spec_.depths[int(action)])
        a = float(np.clip(np.asarray(action).ravel()[0], -1.0, 1.0))
        return (a + 1.0) / 2.0 * self.spec_.max_depth

    def _reward(self) -> float:
        if self.done:
            result = season_result(self.model)
            if self.spec_.reward == "profit":
                return profit(result, self.spec_.prices)
            return result["yield_t_ha"]
        if self.spec_.reward == "dense":
            # relative evapotranspiration of the last simulated day
            et = observations.flux(self, "Tr") + observations.flux(self, "Es")
            et_pot = observations.flux(self, "TrPot") + observations.flux(self, "EsPot")
            return et / et_pot if et_pot > 0 else 0.0
        return 0.0

    def _observe(self) -> np.ndarray:
        if self.done:  # the final observation is never used for a decision
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        obs = observations.observe(self, self.features, self.spec_.noise, self.np_random)
        if self.spec_.scale is not None:
            obs = (obs - np.asarray(self.spec_.scale["mean"])) / np.asarray(self.spec_.scale["std"])
        return obs.astype(np.float32)

