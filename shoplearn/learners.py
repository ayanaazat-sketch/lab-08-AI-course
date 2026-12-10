"""My three learner functions from Lab 07, unchanged in behaviour.

The signatures are the ones ``lab08_core`` expects:

* ``bellman_backup`` is the one-step lookahead of value iteration,
* ``epsilon_greedy`` chooses an order in Q-learning,
* ``q_update`` is the Q-learning update of one (state, action) pair.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """Return q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2].

    ``p_next`` has shape (A, S, S), ``reward`` (S, A), ``v`` (S,). Orders that do not fit have
    all-zero rows in ``p_next`` and ``reward``; the caller ignores them through ``mask``.
    """
    expected_next = p_next @ v            # (A, S): expected value of the next stock
    return reward + gamma * expected_next.T  # (S, A)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability epsilon a uniformly random legal order, otherwise the best legal one."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Move q[state, action] a fraction alpha of the way to r + gamma * max_a' Q(s', a')."""
    best_next = q[next_state, mask[next_state]].max()
    target = reward + gamma * best_next   # no "done" term: the shop never ends
    q[state, action] += alpha * (target - q[state, action])
