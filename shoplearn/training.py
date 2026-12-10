"""Q-learning that can stop and continue.

``Trainer`` runs exactly the loop of ``lab08_core.run_q_learning``, but keeps everything the
loop needs between days in its attributes: the table Q, the visit counts (for the step size),
the agent's random generator, the shop (stock, day of the episode, demand generator) and the
current state. Saving those and restoring them later continues the same run, so training A days
and then B days gives the same table as training A + B days at once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask

from .learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass(frozen=True)
class Settings:
    """What defines a run. Two sessions of one run must have equal settings."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def params(self) -> ShopParams:
        """The shop with this delivery fee."""
        return ShopParams(order_fixed_cost=self.fee)


class Trainer:
    """One Q-learning run, able to stop after any day and continue later."""

    def __init__(self, settings: Settings) -> None:
        """Start a fresh run, set up as ``run_q_learning`` sets it up."""
        self.settings = settings
        self.params = settings.params()
        self.mask = legal_mask(self.params)
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        self.agent_rng = np.random.default_rng(agent_seed)
        self.env = InventoryEnv(self.params)
        self.q = np.zeros(self.mask.shape)
        self.q[~self.mask] = -np.inf
        self.visits = np.zeros(self.mask.shape)
        self.state, _ = self.env.reset(seed=env_seed)
        self.days_trained = 0

    def train(self, days: int) -> None:
        """Live ``days`` more days in the shop. Same loop body as ``run_q_learning``."""
        s = self.settings
        for _ in range(days):
            action = int(epsilon_greedy(self.q, self.state, s.epsilon, self.mask, self.agent_rng))
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = s.alpha / (1.0 + self.visits[self.state, action] / s.half_life)
            self.visits[self.state, action] += 1
            q_update(self.q, self.state, action, reward, next_state, step, GAMMA, self.mask)
            self.state = next_state
            if terminated or truncated:
                self.state, _ = self.env.reset()  # seed=None keeps the demand stream going
            self.days_trained += 1
