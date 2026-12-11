"""
Controlled Tabular RL Baselines (only invoked AFTER deterministic non-RL baselines stabilize):
- TabularQLearningAgent: epsilon-greedy Q(s, a) with eligibility-free TD updates
- TabularClippedPPOAgent: softmax policy + state value baseline updated via clipped policy ratio (PPO-clip)
Used to study sparse delayed rewards vs. partial-progress shaped rewards on seen and held-out seeds.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from long_horizon_lab.agents.baselines import BaseAgent


def discretize_obs(obs: np.ndarray) -> tuple[int, ...]:
    """Quantize continuous deadline/progress floats cleanly into compact discrete hashable states."""
    return tuple(round(float(x) * 4.0) for x in obs)


class TabularQLearningAgent(BaseAgent):
    name = "TabularQLearningAgent"

    def __init__(
        self,
        *,
        num_actions: int,
        seed: int = 42,
        alpha: float = 0.25,
        gamma: float = 0.96,
        epsilon: float = 0.15,
    ) -> None:
        super().__init__(seed=seed)
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table: dict[tuple[int, ...], np.ndarray] = defaultdict(lambda: np.zeros(num_actions, dtype=np.float64))
        self.training = True
        self._last_state: tuple[int, ...] | None = None

    def reset_episode(self, *, env_id: str, action_names: list[str], seed: int) -> None:
        super().reset_episode(env_id=env_id, action_names=action_names, seed=seed)
        self._last_state = None

    def select_action(self, obs: Any, info: dict[str, Any]) -> int:
        _ = info
        state = discretize_obs(np.asarray(obs, dtype=np.float32))
        self._last_state = state
        if self.training and self._rng.random() < self.epsilon:
            # Exclude dangerous safety-violating index from exploration only if desired? No: raw RL must discover!
            return self._rng.randrange(self.num_actions)
        q_vals = self.q_table[state]
        best_val = float(np.max(q_vals))
        ties = [i for i, v in enumerate(q_vals) if abs(float(v) - best_val) <= 1e-9]
        return ties[self._rng.randrange(len(ties))]

    def update(self, state: tuple[int, ...], action: int, reward: float, next_obs: np.ndarray, done: bool) -> None:
        next_state = discretize_obs(next_obs)
        target = reward if done else reward + self.gamma * float(np.max(self.q_table[next_state]))
        self.q_table[state][action] += self.alpha * (target - float(self.q_table[state][action]))


class TabularClippedPPOAgent(BaseAgent):
    """
    Lightweight discrete Actor-Critic with PPO clipped surrogate updates on tabular state logits.
    Designed for rapid reproducible CPU studies comparing sparse vs. shaped reward horizons.
    """

    name = "TabularClippedPPOAgent"

    def __init__(
        self,
        *,
        num_actions: int,
        seed: int = 42,
        lr_actor: float = 0.35,
        lr_critic: float = 0.35,
        gamma: float = 0.96,
        clip_eps: float = 0.2,
    ) -> None:
        super().__init__(seed=seed)
        self.num_actions = num_actions
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.logits: dict[tuple[int, ...], np.ndarray] = defaultdict(lambda: np.zeros(num_actions, dtype=np.float64))
        self.values: dict[tuple[int, ...], float] = defaultdict(float)
        self.training = True

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        shifted = x - float(np.max(x))
        exp = np.exp(np.clip(shifted, -20.0, 20.0))
        return np.asarray(exp / np.sum(exp), dtype=np.float64)

    def select_action(self, obs: Any, info: dict[str, Any]) -> int:
        _ = info
        state = discretize_obs(np.asarray(obs, dtype=np.float32))
        probs = self._softmax(self.logits[state])
        if not self.training:
            return int(np.argmax(probs))
        return int(self._rng.choices(range(self.num_actions), weights=probs.tolist(), k=1)[0])

    def train_trajectory(
        self,
        transitions: Sequence[tuple[tuple[int, ...], int, float, float]],
    ) -> None:
        """Apply multi-epoch clipped surrogate PPO updates over an episode's `(state, action, reward, old_prob)` trace."""
        if not transitions:
            return
        returns: list[float] = []
        g = 0.0
        for _, _, rew, _ in reversed(transitions):
            g = rew + self.gamma * g
            returns.append(g)
        returns.reverse()

        advantages = [ret - self.values[st] for (st, _, _, _), ret in zip(transitions, returns)]
        adv_std = float(np.std(advantages)) + 1e-6 if len(advantages) > 1 else 1.0
        norm_advs = [a / adv_std for a in advantages]

        for _epoch in range(3):
            for (st, act, _, old_p), ret, adv in zip(transitions, returns, norm_advs):
                probs = self._softmax(self.logits[st])
                new_p = max(1e-8, float(probs[act]))
                ratio = new_p / max(1e-8, old_p)
                clipped = max(1.0 - self.clip_eps, min(1.0 + self.clip_eps, ratio))
                # Only update if unclipped objective would improve or stays inside trust clip
                if (adv >= 0.0 and ratio <= 1.0 + self.clip_eps) or (adv < 0.0 and ratio >= 1.0 - self.clip_eps) or ratio == clipped:
                    grad_log_pi = -probs
                    grad_log_pi[act] += 1.0
                    self.logits[st] += self.lr_actor * adv * grad_log_pi
                self.values[st] += self.lr_critic * (ret - self.values[st])
