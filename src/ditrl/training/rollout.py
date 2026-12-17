"""The steps of a rollout as one compiled loop.

`collect` does for many steps what the step loop of ditrl.training.train did in Python: action masks, the policy's actions (ditrl.training.kernels.fused.act_agent, with random numbers drawn from the agents' generator in the order numpy draws them), the environment step (ditrl.training.batch_env.env_step), the rollout buffers, and the stopping rule of every agent.

Within a rollout the weights do not change, and the observation of a season follows from its node in BatchEnv's tree of season beginnings and its budget. So with one environment per agent the policy's outputs (logits or mean, their log-sum-exp, the value) are kept per agent, node and budget until the next update, and a state that comes again skips the forward pass; the action is still drawn with this step's random number. The agents whose outputs are not kept go through the forward pass together (ditrl.training.kernels.fused.policy_rows), so that the processor overlaps their chains of dependent operations. (With several environments per agent the products of a forward pass depend on how many rows it has, so there every step computes them.) It returns to Python only when the rollout is complete, when a learning-curve evaluation is due, or when a masked depth was proposed. `ditrl batch regress compare` checks that training gives the same bits as the Python loop did.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ditrl.crop.pyfloat import numpy_sum
from ditrl.training.batch_env import MASK, env_step
from ditrl.training.kernels.fused import act_agent, policy_rows, sample_row
from ditrl.training.spec import BUDGET_TOLERANCE_MM

DONE, EVALUATE, MASKED = 0, 1, 2


@njit(cache=True)
def collect(t_start, n_steps, envs, steps, eval_every, rule, active, best, stale, n_blocks,
            yields, n_yields, events, n_events,
            pi, vf, log_std, pi_sizes, pi_offsets, vf_sizes, vf_offsets, continuous, agent_rng,
            depths, max_depth, env_rng, env_args, budget, used, constraint, finished, env_obs, node,
            tree_count, buf_obs, buf_actions_d, buf_actions_c, buf_logp, buf_values, buf_rewards, buf_dones,
            buf_masks, obs_now, act_tree, act_out, act_lse, act_value, act_count):
    """Steps t_start .. n_steps-1 of a rollout. Returns (status, next step, steps so far).

    `rule` is (block_steps, tolerance, patience, min_steps). A block of the stopping rule is
    written to events[k] as (agent, step, seasons, mean, best, stopped); obs_now[S, n_obs] is the
    observation before the next step and is updated. env_args are BatchEnv.compiled_args();
    budget, used, constraint, finished, env_obs, node and tree_count are the BatchEnv arrays of
    those names (finished: batch.finished, env_obs: obs) that env_step changes."""
    block_steps, tolerance, patience, min_steps = rule
    n_agents = pi.shape[0]
    n = n_agents * envs
    n_obs = obs_now.shape[1]
    n_act = depths.shape[0] if not continuous else 1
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
    # the agents whose policy outputs are computed in this step, side by side (policy_rows)
    width = max(pi_sizes.max(), vf_sizes.max())
    todo = np.empty(n_agents, np.int64)
    slot_of = np.empty(n_agents, np.int64)
    rows_out = np.empty((n_agents, n_act), np.float32)
    rows_lse = np.empty(n_agents, np.float32)
    rows_value = np.empty(n_agents, np.float32)
    x_ws = np.empty(n_agents * n_obs, np.float32)
    h0 = np.empty(n_agents * width, np.float32)
    h1 = np.empty(n_agents * width, np.float32)
    xs = np.empty(width, np.float32)
    ys = np.empty(width, np.float32)
    bits = np.empty(1)
    bits_int = bits.view(np.int64)
    for t in range(t_start, n_steps):
        for b in range(n):
            a, e = b // envs, b % envs
            obs3[a, e, :] = obs_now[b, :]
            if not continuous:   # as ditrl.training.sb3: only the "mask" constraint masks the policy
                masked = constraint[b] == MASK
                for j in range(n_act):
                    masks[a, e, j] = (not masked
                                      or depths[j] <= budget[b] - used[b] + BUDGET_TOLERANCE_MM)
        # the random numbers of FusedAgents.act: uniforms[A, E], then normals[A, E, n_act]
        for a in range(n_agents):
            for e in range(envs):
                uniforms[a, e] = agent_rng.random(dtype=np.float32)
        if continuous:
            for a in range(n_agents):
                for e in range(envs):
                    for j in range(n_act):
                        normals[a, e, j] = agent_rng.standard_normal(dtype=np.float32)
        if envs == 1:   # policy outputs kept per agent, tree node and budget
            if act_count[1] != tree_count[3]:   # the tree started again: node numbers changed
                act_tree.clear()
                act_count[0] = 0
                act_count[1] = tree_count[3]
            n_todo = 0
            for a in range(n_agents):
                if finished[a]:   # an agent that stopped: its actions are never used
                    continue
                bits[0] = budget[a]
                key = (np.int64(a), node[a], bits_int[0])
                slot = -1
                if node[a] >= 0 and key in act_tree:
                    slot = act_tree[key]
                act_count[3] += 1
                if slot >= 0:
                    act_count[2] += 1
                else:
                    todo[n_todo] = a
                    n_todo += 1
                slot_of[a] = slot
            if n_todo > 0:
                policy_rows(todo[:n_todo], pi, vf, pi_sizes, pi_offsets, vf_sizes, vf_offsets,
                            obs3, masks, not continuous, continuous, rows_out, rows_lse,
                            rows_value, x_ws, h0, h1, xs, ys)
            for i in range(n_todo):   # kept in agent order, as one agent at a time did
                a = todo[i]
                if node[a] >= 0 and act_count[0] < act_out.shape[0]:
                    bits[0] = budget[a]
                    new = act_count[0]
                    for j in range(n_act):
                        act_out[new, j] = rows_out[i, j]
                    act_lse[new] = rows_lse[i]
                    act_value[new] = rows_value[i]
                    act_tree[(np.int64(a), node[a], bits_int[0])] = new
                    act_count[0] = new + 1
                slot_of[a] = -1 - i   # computed now: row i of rows_out
            for a in range(n_agents):
                if finished[a]:
                    continue
                slot = slot_of[a]
                if slot >= 0:
                    row, lse, value = act_out[slot], act_lse[slot], act_value[slot]
                else:
                    row, lse, value = rows_out[-1 - slot], rows_lse[-1 - slot], rows_value[-1 - slot]
                sample_row(a, row, lse, value, log_std, masks, not continuous, continuous,
                           uniforms, normals, actions_d, actions_c, logp, values)
        else:
            for a in range(n_agents):
                if finished[a * envs]:   # an agent that stopped (all its seasons are finished)
                    continue
                act_agent(a, pi, vf, log_std, pi_sizes, pi_offsets, vf_sizes, vf_offsets, obs3,
                          masks, not continuous, continuous, False, uniforms, normals, actions_d,
                          actions_c, logp, values)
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
        obs_now[:, :] = env_obs
        steps += envs
        for b in range(n):
            if done[b]:
                a = b // envs
                yields[a, n_yields[a]] = ended_yield[b]
                n_yields[a] += 1
        # stopping rule per agent, checked at every step as ditrl.training.sb3 does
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
