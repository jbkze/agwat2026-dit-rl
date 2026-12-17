"""Training many agents side by side on one BatchEnv.

The agents of a group share features, actions, decision interval and PPO settings, and may differ in site budget, budget handling, reward, penalty, training years, observation scaling and seed. Each agent gets `envs_per_agent` environments, and a rollout collects `n_steps` samples per agent across them, so the size of an update is the same as with stable-baselines3 and one environment. The default is one environment per agent, as in the campaign: with 16, DRL1 with the stepwise reward learned less in Tunis (8.54 against 9.70 t/ha at 500 mm, 10 seeds), with one it matched stable-baselines3 (9.67). The speed comes from the number of agents in a group, not from environments per agent.

The rules are those of ditrl.training.sb3, per agent: training stops once the mean yield of the training seasons finished in a block of `block_steps` steps has not beaten the best earlier block by more than `tolerance` for `patience` blocks (never before `min_steps`, at the latest at `max_steps`), a stopped agent is frozen and the policy after its last update is the one tested, and every `eval_every` steps the policy is run on the validation years with deterministic actions for the learning curve.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from numba import types
from numba.typed import Dict

from ditrl.training.batch_env import CONSTRAINTS, BatchEnv
from ditrl.training.kernels.fused import FusedAgents, advantages as fused_advantages
from ditrl.training.ppo import Agents, PPOConfig, to_tensor
from ditrl.training.rollout import EVALUATE, MASKED, collect
from ditrl.crop.season import StartStates


@dataclass
class AgentJob:
    """One training: what differs between the agents of a group."""
    name: str
    seed: int
    budget: float | list[float]   # a list: every training season draws one, tests use each
    constraint: str
    reward: str
    train_years: list[int]
    val_years: list[int]
    test_years: list[int]
    penalty: float = 0.0
    dense_weight: float = 1.0     # weight of the stepwise relative ET (reward "dense")
    normalize: bool = False
    normalize_seasons: int = 20

    @property
    def budgets(self) -> list[float]:
        return [float(b) for b in np.atleast_1d(self.budget)]


@dataclass
class Group:
    """What the agents of a group share."""
    features: list[str]
    interval: int
    ppo: PPOConfig
    training: dict                     # block_steps, tolerance, patience, min_steps, max_steps
    eval_every: int
    envs_per_agent: int = 1      # as stable-baselines3 collects: one environment per agent
    depths: list[float] | None = None
    max_depth: float | None = None
    prices: dict = field(default_factory=dict)


@dataclass
class Outcome:
    """What one training produced, in the form of ditrl.tasks' result files."""
    steps_trained: int = 0
    stopped_by: str = "max_steps"
    blocks: list = field(default_factory=list)
    curve: list = field(default_factory=list)
    seasons: dict = field(default_factory=dict)
    scale: tuple | None = None


def _env(starts, group: Group, jobs: list[AgentJob], per_agent: int, years_of, *,
         scale=None, seed=0, auto_reset=True, cache_size=600_000) -> BatchEnv:
    rep = lambda values: [v for v in values for _ in range(per_agent)]   # noqa: E731
    return BatchEnv(starts, group.features, group.interval, rep([j.budgets for j in jobs]),
                    rep([j.constraint for j in jobs]), rep([j.reward for j in jobs]),
                    rep([years_of(j) for j in jobs]), depths=group.depths,
                    max_depth=group.max_depth, penalties=rep([j.penalty for j in jobs]),
                    dense_weights=rep([j.dense_weight for j in jobs]),
                    scale=None if scale is None else rep(scale), prices=group.prices, seed=seed,
                    auto_reset=auto_reset, cache_size=cache_size)


def _random_actions(env: BatchEnv, rng: np.random.Generator):
    if env.depths is None:
        return rng.uniform(-1.0, 1.0, size=(env.n, 1)).astype(np.float32)
    masks = env.action_masks()
    masked = env.constraint == CONSTRAINTS["mask"]
    allowed = np.where(masked[:, None], masks, True)
    # a uniform choice among the allowed depths of each season
    u = rng.random(allowed.shape) * allowed
    return u.argmax(1)


def observation_scales(starts, group: Group, jobs: list[AgentJob], seed: int) -> list:
    """Mean and standard deviation of every observation value under random decisions on the
    training years (as ditrl.training.sb3.observation_scale), for the jobs that normalize."""
    chosen = [j for j in jobs if j.normalize]
    scales = [None] * len(jobs)
    if not chosen:
        return scales
    per = max(j.normalize_seasons for j in chosen)
    env = _env(starts, group, chosen, per, lambda j: j.train_years, seed=seed, auto_reset=False,
               cache_size=0)
    env.reset()
    rng = np.random.default_rng(seed)
    rows = [[] for _ in chosen]
    while not env.finished.all():
        running = ~env.finished
        for b in np.flatnonzero(running):
            rows[b // per].append(env.obs[b].copy())
        env.step(_random_actions(env, rng))
    for i, job in enumerate(chosen):
        r = np.vstack(rows[i])
        std = r.std(axis=0)
        scales[jobs.index(job)] = (r.mean(axis=0), np.where(std > 0, std, 1.0))
    return scales


class Evaluation:
    """Deterministic seasons of every agent on its years of one split (val or test), at each of
    its budgets."""

    def __init__(self, starts, group: Group, jobs: list[AgentJob], scales, split: str):
        cases = [[(y, b) for b in j.budgets for y in getattr(j, f"{split}_years")] for j in jobs]
        self.per = max(len(c) for c in cases)
        self.lengths = [len(c) for c in cases]
        padded = [c + [c[-1]] * (self.per - len(c)) for c in cases]
        self.years = [y for c in padded for y, _ in c]
        self.budgets = [b for c in padded for _, b in c]
        self.env = _env(starts, group, jobs, self.per, lambda j: getattr(j, f"{split}_years"),
                        scale=scales, auto_reset=False, cache_size=20_000)

    def __call__(self, agents: Agents) -> list[list[dict]]:
        return _evaluate(self.env, agents, self.lengths, self.per, self.years, self.budgets)


def _evaluate(env: BatchEnv, agents, lengths, per, years, budgets) -> list[list[dict]]:
    n_agents = len(lengths)
    obs = env.reset(years=years, budgets=budgets)
    results = [dict() for _ in range(env.n)]
    while not env.finished.all():
        masks = None
        if env.depths is not None:   # only the "mask" constraint masks the policy
            masked = env.constraint == CONSTRAINTS["mask"]
            allowed = np.where(masked[:, None], env.action_masks(), True)
            masks = torch.as_tensor(allowed).view(n_agents, per, -1)
        actions, _, _ = agents.act(to_tensor(obs).view(n_agents, per, -1), masks, deterministic=True)
        actions = actions.view(env.n, -1).numpy() if agents.continuous else actions.view(-1).numpy()
        obs, _, _, ended = env.step(actions)
        for k, b in enumerate(ended["index"]):
            results[b] = {"year": int(ended["year"][k]), "budget_mm": float(budgets[b]),
                          "yield_t_ha": float(ended["yield_t_ha"][k]),
                          "irrigation_mm": float(ended["irrigation_mm"][k]),
                          "crop_dead": bool(ended["crop_dead"][k])}
    return [results[a * per: a * per + lengths[a]] for a in range(n_agents)]


def train_group(starts: StartStates, group: Group, jobs: list[AgentJob], seed: int = 0,
                log=print, keep: dict | None = None) -> list[Outcome]:
    """Train every job of the group to its stopping point; returns one Outcome per job. The
    steps of a rollout run compiled (ditrl.training.rollout), and so does the update
    (ditrl.training.kernels.fused). With a `keep` dict, the trained agents are left in keep["agents"]."""
    cfg, rule = group.ppo, group.training
    A, E = len(jobs), group.envs_per_agent
    if cfg.n_steps % E or rule["block_steps"] % E or group.eval_every % E:
        raise ValueError("n_steps, block_steps and eval_every must be multiples of envs_per_agent")
    T = cfg.n_steps // E
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    t0 = time.perf_counter()
    scales = observation_scales(starts, group, jobs, seed)
    env = _env(starts, group, jobs, E, lambda j: j.train_years, scale=scales, seed=seed)
    continuous = group.depths is None
    n_actions = 1 if continuous else len(group.depths)
    agents = FusedAgents(env.width, n_actions, continuous, cfg, [j.seed for j in jobs])
    if keep is not None:
        keep["agents"] = agents
    out = [Outcome(scale=s) for s in scales]
    evaluate_val = Evaluation(starts, group, jobs, scales, "val")
    evaluate_test = Evaluation(starts, group, jobs, scales, "test")

    steps = 0
    active = np.ones(A, bool)
    best = np.full(A, -np.inf)
    stale = np.zeros(A, np.int64)
    n_blocks = np.zeros(A, np.int64)
    # yields of the seasons finished in the current block of each agent: at most one per step
    yields = np.zeros((A, rule["block_steps"] + 2 * E))
    n_yields = np.zeros(A, np.int64)
    events = np.zeros((rule["max_steps"] // rule["block_steps"] * A + A, 6))
    n_events = np.zeros(1, np.int64)
    rule_args = (int(rule["block_steps"]), float(rule["tolerance"]), int(rule["patience"]),
                 int(rule["min_steps"]))
    n_act = n_actions
    bufs = {"obs": np.zeros((T, A, E, env.width), np.float32),
            "actions_d": np.zeros((T, A, E), np.int64),
            "actions_c": np.zeros((T, A, E, n_act), np.float32),
            "log_probs": np.zeros((T, A, E), np.float32), "values": np.zeros((T, A, E), np.float32),
            "rewards": np.zeros((T, A, E), np.float32), "dones": np.zeros((T, A, E), np.float32),
            "masks": np.zeros((T, A, E, n_act), np.bool_)}
    depths = np.zeros(0) if continuous else env.depths
    act_out = np.zeros((T * A if E == 1 else 1, n_act), np.float32)
    act_lse = np.zeros(act_out.shape[0], np.float32)
    act_value = np.zeros(act_out.shape[0], np.float32)
    act_count = np.zeros(4, np.int64)   # outputs kept, the tree restart they belong to, hits, calls
    max_depth = env.max_depth if continuous else 0.0
    obs = env.reset()
    log(f"group of {A} agents x {E} environments: setup {time.perf_counter() - t0:.1f} s")
    t_rollout = t_update = t_eval = 0.0
    keep_counts = keep if keep is not None else {}
    keep_counts["act_count"] = act_count
    seen_events = 0
    while active.any() and steps < rule["max_steps"]:
        t = 0
        # policy outputs of this rollout per agent, tree node and budget (rollout.collect), new
        # with every update, since the weights change: a typed Dict has no clear() of its own in
        # Python, and the generic one pops its up to T * A entries one call at a time
        act_tree = Dict.empty(key_type=types.UniTuple(types.int64, 3), value_type=types.int64)
        act_count[0] = 0
        while t < T:
            tr = time.perf_counter()
            status, t, steps = collect(
                t, T, E, steps, group.eval_every, rule_args, active, best, stale, n_blocks,
                yields, n_yields, events, n_events, agents.pi_flat, agents.vf_flat,
                agents.log_std, agents.pi_layout.sizes, agents.pi_layout.offsets,
                agents.vf_layout.sizes, agents.vf_layout.offsets, continuous, agents.rng, depths,
                max_depth, env.rng, env.compiled_args(), bufs["obs"], bufs["actions_d"],
                bufs["actions_c"], bufs["log_probs"], bufs["values"], bufs["rewards"],
                bufs["dones"], bufs["masks"], obs, env.node, env.tree_count, act_tree,
                act_out, act_lse, act_value, act_count)
            t_rollout += time.perf_counter() - tr
            if status == MASKED:
                raise RuntimeError("a masked depth was proposed")
            for a, step, seasons, mean, best_so_far, stopped in events[seen_events:n_events[0]]:
                a, step = int(a), int(step)
                out[a].blocks.append({"step": step, "seasons": int(seasons),
                                      "mean_training_yield": float(mean),
                                      "best_so_far": float(best_so_far)})
                if stopped:
                    out[a].stopped_by = "converged"
                    out[a].steps_trained = step
            seen_events = int(n_events[0])
            if status == EVALUATE:
                te = time.perf_counter()
                seasons = evaluate_val(agents)
                for a in np.flatnonzero(active):
                    y = [s["yield_t_ha"] for s in seasons[a]]
                    out[a].curve.append({"step": steps, "val_mean_yield": float(np.mean(y)),
                                         "val_min_yield": float(np.min(y))})
                t_eval += time.perf_counter() - te
        if not active.any():
            break
        tu = time.perf_counter()
        last = agents.value(to_tensor(obs).view(A, E, -1))
        rollout = {"obs": torch.from_numpy(bufs["obs"]),
                   "actions": torch.from_numpy(bufs["actions_c" if continuous else "actions_d"]),
                   "log_probs": torch.from_numpy(bufs["log_probs"])}   # [T, A, E, ...]
        if not continuous:
            rollout["masks"] = torch.from_numpy(bufs["masks"])
        # advantages and returns, agent-major [A, T * E] as the update takes the samples
        adv, ret = np.empty((A, T * E), np.float32), np.empty((A, T * E), np.float32)
        fused_advantages(bufs["rewards"], bufs["values"], bufs["dones"], last.numpy(),
                         np.float32(cfg.gamma), np.float32(cfg.gamma * cfg.gae_lambda), adv, ret)
        flat = lambda x: x.transpose(0, 1).reshape(A, T * E, *x.shape[3:])   # noqa: E731
        data = {"obs": flat(rollout["obs"]), "actions": flat(rollout["actions"]),
                "log_probs": flat(rollout["log_probs"]), "advantages": torch.from_numpy(adv),
                "returns": torch.from_numpy(ret)}
        if "masks" in rollout:
            data["masks"] = flat(rollout["masks"])
        agents.update(data, torch.as_tensor(active), generator)
        t_update += time.perf_counter() - tu
        if steps % (10 * cfg.n_steps) == 0:
            log(f"  {steps:8d} steps per agent, {active.sum()} of {A} still training, "
                f"{time.perf_counter() - t0:7.1f} s (rollout {t_rollout:.1f}, "
                f"update {t_update:.1f}, eval {t_eval:.1f})")
    for a in np.flatnonzero(active):
        out[a].steps_trained = steps
    te = time.perf_counter()
    for split, run in (("test", evaluate_test), ("val", evaluate_val)):
        for a, seasons in enumerate(run(agents)):
            out[a].seasons[split] = seasons
    for o in out:   # the curve ends with the policy that is tested, as in ditrl.training.sb3
        if not o.curve or o.curve[-1]["step"] != o.steps_trained:
            y = [s["yield_t_ha"] for s in o.seasons["val"]]
            o.curve.append({"step": o.steps_trained, "val_mean_yield": float(np.mean(y)),
                            "val_min_yield": float(np.min(y))})
    t_eval += time.perf_counter() - te
    total = time.perf_counter() - t0
    log(f"done: {total:.1f} s for {A} agents, {sum(o.steps_trained for o in out)} agent steps "
        f"({sum(o.steps_trained for o in out) / total:.0f} per second); rollout {t_rollout:.1f} s, "
        f"update {t_update:.1f} s, eval {t_eval:.1f} s")
    return out
