"""The steps of a rollout as one compiled loop.

`collect` does for many steps what the step loop of ditrl.batch.train did in Python: action masks, the policy's actions (ditrl.batch.fused.act_agent, with random numbers drawn from the agents' generator in the order numpy draws them), the environment step (ditrl.batch.env.env_step), the rollout buffers, and the stopping rule of every agent. It returns to Python only when the rollout is complete, when a learning-curve evaluation is due, or when a masked depth was proposed. `ditrl batch regress compare` checks that training gives the same bits as the Python loop did.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ditrl.batch.env import BUDGET_TOLERANCE_MM, env_step
from ditrl.batch.fused import act_agent
from ditrl.compiled.pyfloat import numpy_sum

DONE, EVALUATE, MASKED = 0, 1, 2


@njit(cache=True)
def collect(t_start, n_steps, envs, steps, eval_every, rule, active, best, stale, n_blocks,
            yields, n_yields, events, n_events,
            pi, vf, log_std, pi_sizes, pi_offsets, vf_sizes, vf_offsets, continuous, agent_rng,
            depths, max_depth, env_rng, env_args,
            buf_obs, buf_actions_d, buf_actions_c, buf_logp, buf_values, buf_rewards, buf_dones,
            buf_masks, obs_now):
    """Steps t_start .. n_steps-1 of a rollout. Returns (status, next step, steps so far).

    `rule` is (block_steps, tolerance, patience, min_steps). A block of the stopping rule is
    written to events[k] as (agent, step, seasons, mean, best, stopped); obs_now[S, n_obs] is the
    observation before the next step and is updated."""
    block_steps, tolerance, patience, min_steps = rule
    n_agents = pi.shape[0]
    n = n_agents * envs
    n_obs = obs_now.shape[1]
    n_act = depths.shape[0] if not continuous else 1
    budget, used, finished = env_args[0], env_args[1], env_args[24]
    obs3 = np.empty((n_agents, envs, n_obs), np.float32)
    masks = np.zeros((n_agents, envs, max(n_act, 1)), np.bool_)
    uniforms = np.empty((n_agents, envs), np.float32)
    normals = np.zeros((n_agents, envs, n_act), np.float32)
    actions_d = np.zeros((n_agents, envs), np.int64)
    actions_c = np.zeros((n_agents, envs, n_act), np.float32)
    logp = np.zeros((n_agents, envs), np.float32)
    values = np.zeros((n_agents, envs), np.float32)
    proposed = np.empty(n)
    reward = np.zeros(n)
    done = np.zeros(n, np.bool_)
    ended_year = np.zeros(n, np.int64)
    ended_dead = np.zeros(n, np.bool_)
    ended_yield = np.zeros(n)
    ended_irrigation = np.zeros(n)
    for t in range(t_start, n_steps):
        for b in range(n):
            a, e = b // envs, b % envs
            obs3[a, e, :] = obs_now[b, :]
            if not continuous:
                for j in range(n_act):
                    masks[a, e, j] = depths[j] <= budget[b] - used[b] + BUDGET_TOLERANCE_MM
        # the random numbers of FusedAgents.act: uniforms[A, E], then normals[A, E, n_act]
        for a in range(n_agents):
            for e in range(envs):
                uniforms[a, e] = agent_rng.random(dtype=np.float32)
        if continuous:
            for a in range(n_agents):
                for e in range(envs):
                    for j in range(n_act):
                        normals[a, e, j] = agent_rng.standard_normal(dtype=np.float32)
        for a in range(n_agents):
            act_agent(a, pi, vf, log_std, pi_sizes, pi_offsets, vf_sizes, vf_offsets, obs3, masks,
                      not continuous, continuous, False, uniforms, normals, actions_d, actions_c,
                      logp, values)
        for b in range(n):
            a, e = b // envs, b % envs
            if continuous:
                x = min(max(actions_c[a, e, 0], np.float32(-1.0)), np.float32(1.0))
                proposed[b] = (np.float64(x) + 1.0) / 2.0 * max_depth
            else:
                proposed[b] = depths[actions_d[a, e]]
        if env_step(proposed, env_rng, *env_args, reward, done, ended_year, ended_yield,
                    ended_irrigation, ended_dead):
            return MASKED, t, steps
        buf_obs[t] = obs3
        buf_logp[t] = logp
        buf_values[t] = values
        if continuous:
            buf_actions_c[t] = actions_c
        else:
            buf_actions_d[t] = actions_d
            buf_masks[t] = masks
        for b in range(n):
            a, e = b // envs, b % envs
            buf_rewards[t, a, e] = np.float32(reward[b])
            buf_dones[t, a, e] = np.float32(1.0) if done[b] else np.float32(0.0)
        obs_now[:, :] = env_args[-1]
        steps += envs
        for b in range(n):
            if done[b]:
                a = b // envs
                yields[a, n_yields[a]] = ended_yield[b]
                n_yields[a] += 1
        # stopping rule per agent, checked at every step as ditrl.drl does
        for a in range(n_agents):
            if not active[a]:
                continue
            if steps < (n_blocks[a] + 1) * block_steps or n_yields[a] == 0:
                continue
            mean = numpy_sum(yields[a, :n_yields[a]]) / n_yields[a]
            stale[a] = 0 if mean > best[a] + tolerance else stale[a] + 1
            best[a] = max(best[a], mean)
            k = n_events[0]
            events[k, 0] = a
            events[k, 1] = steps
            events[k, 2] = n_yields[a]
            events[k, 3] = mean
            events[k, 4] = best[a]
            events[k, 5] = 0.0
            n_blocks[a] += 1
            n_yields[a] = 0
            if stale[a] >= patience and steps >= min_steps:
                active[a] = False
                events[k, 5] = 1.0
                for e in range(envs):   # its seasons stop and are not restarted
                    finished[a * envs + e] = True
            n_events[0] = k + 1
        if steps % eval_every == 0:
            return EVALUATE, t + 1, steps
    return DONE, n_steps, steps
