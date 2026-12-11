"""
Bandit Baselines (Epsilon-Greedy Multi-Armed Bandit & LinUCB Contextual Bandit)
for comparison against Temporal-Difference Q-Learning and Clipped-PPO under delayed rewards.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from long_horizon_lab.agents.baselines import BaseAgent


class EpsilonGreedyBanditAgent(BaseAgent):
    """Non-contextual multi-armed bandit treating every step as an independent pull."""

    name = "EpsilonGreedyBanditAgent"

    def __init__(self, num_actions: int, *, epsilon: float = 0.15, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self.num_actions = num_actions
        self.epsilon = epsilon
        self.counts = np.zeros(num_actions, dtype=np.float64)
        self.values = np.zeros(num_actions, dtype=np.float64)
        self.training = True

    def select_action(self, obs: object, info: dict[str, object]) -> int:
        _ = (obs, info)
        if self.training and self._rng.random() < self.epsilon:
            return self._rng.randrange(self.num_actions)
        return int(np.argmax(self.values))

    def update(self, action: int, reward: float) -> None:
        self.counts[action] += 1.0
        n = self.counts[action]
        self.values[action] += (reward - self.values[action]) / n


class LinearContextualBanditAgent(BaseAgent):
    """
    Disjoint LinUCB contextual bandit baseline using current observation vector `obs`,
    but lacking multi-step value propagation / credit assignment across horizons.
    """

    name = "LinearContextualBanditAgent"

    def __init__(self, obs_dim: int, num_actions: int, *, alpha: float = 0.5, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.alpha = alpha
        self.training = True
        self.a_mats = [np.eye(obs_dim, dtype=np.float64) for _ in range(num_actions)]
        self.b_vecs = [np.zeros(obs_dim, dtype=np.float64) for _ in range(num_actions)]

    def _feat(self, obs: object) -> np.ndarray[Any, Any]:
        arr: np.ndarray[Any, Any] = np.asarray(obs, dtype=np.float64).flatten()
        if arr.shape[0] < self.obs_dim:
            arr = np.pad(arr, (0, self.obs_dim - arr.shape[0]))
        return arr[: self.obs_dim]

    def select_action(self, obs: object, info: dict[str, object]) -> int:
        _ = info
        x = self._feat(obs)
        scores = np.zeros(self.num_actions, dtype=np.float64)
        for a in range(self.num_actions):
            a_inv = np.linalg.inv(self.a_mats[a])
            theta = a_inv @ self.b_vecs[a]
            unc = float(np.sqrt(max(0.0, float(x.T @ a_inv @ x))))
            scores[a] = float(theta @ x) + (self.alpha * unc if self.training else 0.0)
        return int(np.argmax(scores))

    def update(self, obs: object, action: int, reward: float) -> None:
        x = self._feat(obs)
        self.a_mats[action] += np.outer(x, x)
        self.b_vecs[action] += float(reward) * x
