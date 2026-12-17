"""The cache of season states for CompiledYields.evaluate_decisions, and its compiled kernels."""

from __future__ import annotations

import numpy as np
from numba import njit, typed, types


class StateCache:
    """Season states by the decisions that led to them (CompiledYields.evaluate_decisions), as a
    tree: node `years + k` holds state k and is reached from its parent node by one decision; the
    nodes 0 .. years - 1 are the seasons' starts. It holds at most `size` states and starts empty
    again when a call might need more room than is left."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.setup = None
        self.children = None
        self.count = np.zeros(1, np.int64)   # states held

    def prepare(self, setup: tuple, state_bytes: int, final_columns: int, needed: int) -> None:
        """Empty the cache if it is full or belongs to other years or decision days."""
        if needed > self.size:
            raise ValueError(f"one call may add {needed} states, the cache holds {self.size}")
        if setup != self.setup or self.count[0] + needed > self.size:
            if setup != self.setup:
                self.setup = setup
                self.state = np.empty((self.size, state_bytes), np.uint8)
                self.t_now = np.empty(self.size, np.int64)
                self.finished = np.empty(self.size, np.bool_)
                self.final = np.empty((self.size, final_columns))
            self.children = typed.Dict.empty(types.UniTuple(types.float64, 2), types.int64)
            self.count[0] = 0


@njit(cache=True)
def find_nodes(children, n_years, decisions, start, node):
    """For season r = i * years + y: the deepest node along decisions[i] from the start of year y,
    and its depth (the number of decisions behind its state)."""
    for i in range(decisions.shape[0]):
        for y in range(n_years):
            r = i * n_years + y
            at = y
            depth = 0
            for j in range(decisions.shape[1]):
                key = (float(at), decisions[i, j])
                if key not in children:
                    break
                at = children[key]
                depth = j + 1
            start[r] = depth
            node[r] = at


@njit(cache=True)
def load_states(j, start, node, n_years, c_state, c_t_now, c_finished, c_final, raw, t_now,
                finished, final):
    """The stored states of the seasons that continue from decision j > 0 into their rows."""
    if j == 0:
        return
    for r in range(start.shape[0]):
        if start[r] == j:
            k = node[r] - n_years
            raw[r] = c_state[k]
            t_now[r] = c_t_now[k]
            finished[r] = c_finished[k]
            final[r] = c_final[k]


@njit(cache=True)
def store_states(j, start, node, n_years, decisions, children, count, c_state, c_t_now,
                 c_finished, c_final, raw, t_now, finished, final):
    """After decision j: the node of every running season moves on by its decision, and a new
    node stores the season's state."""
    for r in range(start.shape[0]):
        if start[r] > j:
            continue
        key = (float(node[r]), decisions[r // n_years, j])
        if key in children:
            child = children[key]
        else:
            k = count[0]
            count[0] = k + 1
            child = n_years + k
            children[key] = child
            c_state[k] = raw[r]
            c_t_now[k] = t_now[r]
            c_finished[k] = finished[r]
            c_final[k] = final[r]
        node[r] = child
