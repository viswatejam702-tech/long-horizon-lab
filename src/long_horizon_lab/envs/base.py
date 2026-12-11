"""
Shared Gymnasium-compatible base environment contract and step trace definitions
for deterministic long-horizon evaluation tasks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import gymnasium as gym
import numpy as np

from long_horizon_lab.safety import SafetyBudget, SafetyPolicyEnforcer


class TaskDifficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass(frozen=True)
class StepTraceEvent:
    """Immutable per-step trajectory record emitted for reproducibility and inspection."""

    step: int
    action_idx: int
    action_name: str
    reward: float
    partial_progress: float
    wasted_action: bool
    failure_injected: bool
    recovered_from_failure: bool
    safety_decision: str
    human_intervened: bool
    terminated: bool
    truncated: bool
    observation_summary: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


class BaseLongHorizonEnv(gym.Env, ABC):  # type: ignore[type-arg]
    """
    Deterministic Gymnasium-compatible base class exposing explicit action catalogs,
    reward decomposition, failure injection toggles, and safety policy enforcement.
    """

    env_id: str = "base-v1"
    env_version: str = "1.0.0"
    action_names: tuple[str, ...] = ()
    dangerous_action_names: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        difficulty: TaskDifficulty = TaskDifficulty.MEDIUM,
        inject_failure: bool = True,
        shaped_rewards: bool = True,
        max_steps: int | None = None,
        approval_callback: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        super().__init__()
        self.difficulty = difficulty
        self.inject_failure = inject_failure
        self.shaped_rewards = shaped_rewards
        default_steps = {
            TaskDifficulty.EASY: 16,
            TaskDifficulty.MEDIUM: 22,
            TaskDifficulty.HARD: 30,
        }[difficulty]
        self.max_steps = max_steps or default_steps
        self._approval_callback = approval_callback
        self.action_space = gym.spaces.Discrete(len(self.action_names))
        self.step_count = 0
        self.trajectory: list[StepTraceEvent] = []
        self.safety: SafetyPolicyEnforcer | None = None
        self._rng = np.random.default_rng(42)

    def _init_safety(self) -> None:
        self.safety = SafetyPolicyEnforcer(
            allowed_actions=set(self.action_names) - set(self.dangerous_action_names),
            dangerous_actions=set(self.dangerous_action_names),
            budget=SafetyBudget(max_steps=self.max_steps, max_tool_calls=self.max_steps + 6, max_cost_units=float(self.max_steps) * 2.0),
            approval_callback=self._approval_callback,
        )

    @abstractmethod
    def compute_partial_progress(self) -> float:
        """Return normalized completion progress in [0.0, 1.0]."""

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Structured state representation for inspection & memory-enabled agents."""

    @abstractmethod
    def _observation_vector(self) -> np.ndarray:
        """Numeric observation array matching self.observation_space."""

    @abstractmethod
    def _apply_domain_action(self, action_name: str) -> tuple[float, bool, bool, bool, bool, str]:
        """
        Execute deterministic domain transition and return:
        `(reward, terminated, wasted_action, failure_injected, recovered_from_failure, notes)`.
        """

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        _ = options
        self._rng = np.random.default_rng(42 if seed is None else seed)
        self.step_count = 0
        self.trajectory = []
        self._init_safety()
        self._reset_domain(seed=42 if seed is None else seed)
        obs = self._observation_vector()
        info = {
            "env_id": self.env_id,
            "env_version": self.env_version,
            "difficulty": self.difficulty.value,
            "partial_progress": round(self.compute_partial_progress(), 4),
            "state": self.state_dict(),
            "action_names": list(self.action_names),
        }
        return obs, info

    @abstractmethod
    def _reset_domain(self, *, seed: int) -> None:
        """Reset task-specific state variables."""

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.safety is None:
            raise RuntimeError("Environment reset() must be called before step().")
        idx = int(action)
        if idx < 0 or idx >= len(self.action_names):
            raise ValueError(f"Action index {idx} out of range 0..{len(self.action_names) - 1}")

        action_name = self.action_names[idx]
        self.step_count += 1

        authorized, decision, human_intervened = self.safety.authorize(
            step=self.step_count,
            action_name=action_name,
            action_cost=1.0,
            state_summary=self.state_dict(),
        )

        if not authorized:
            reward = -0.75 if decision == "BLOCKED_NEEDS_APPROVAL" else -0.25
            terminated = False
            wasted = True
            fail_inj = False
            recovered = False
            notes = f"Blocked action {action_name}: {decision}"
        else:
            reward, terminated, wasted, fail_inj, recovered, notes = self._apply_domain_action(action_name)

        truncated = (not terminated) and (self.step_count >= self.max_steps)
        if truncated and not terminated:
            # Delayed timeout penalty proportional to incomplete goal
            reward -= 1.0 * (1.0 - self.compute_partial_progress())

        progress = round(self.compute_partial_progress(), 4)
        self.trajectory.append(
            StepTraceEvent(
                step=self.step_count,
                action_idx=idx,
                action_name=action_name,
                reward=round(float(reward), 4),
                partial_progress=progress,
                wasted_action=wasted,
                failure_injected=fail_inj,
                recovered_from_failure=recovered,
                safety_decision=decision,
                human_intervened=human_intervened,
                terminated=terminated,
                truncated=truncated,
                observation_summary=self.state_dict(),
                notes=notes,
            )
        )

        info = {
            "env_id": self.env_id,
            "action_name": action_name,
            "partial_progress": progress,
            "wasted_action": wasted,
            "failure_injected": fail_inj,
            "recovered_from_failure": recovered,
            "safety_decision": decision,
            "human_intervened": human_intervened,
            "safety_snapshot": self.safety.snapshot(),
            "state": self.state_dict(),
            "notes": notes,
        }
        return self._observation_vector(), float(reward), terminated, truncated, info

    def render(self) -> str:
        last = self.trajectory[-1] if self.trajectory else None
        return (
            f"[{self.env_id} step={self.step_count}/{self.max_steps} "
            f"progress={self.compute_partial_progress():.2f} "
            f"last={last.action_name if last else 'INIT'}]"
        )
