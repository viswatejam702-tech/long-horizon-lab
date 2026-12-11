"""
Environment 1: Multi-Step Software Maintenance Task (sw-maint-v1)
Studies dependency-ordered bug resolution, regression failure injection,
rollback checkpoints, compounding corrupted state, and dangerous force-reset gating.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np

from .base import BaseLongHorizonEnv, TaskDifficulty


class SoftwareMaintenanceEnv(BaseLongHorizonEnv):
    env_id = "sw-maint-v1"
    env_version = "1.0.0"
    action_names: tuple[str, ...] = (
        "inspect_repo",          # 0: reveals broken modules (auth -> billing -> cache)
        "run_tests",             # 1: verifies current pass status (required cleanly after patches)
        "apply_patch_auth",      # 2: step 1 dependency
        "apply_patch_billing",   # 3: requires auth patched first (or creates corrupted state!)
        "sync_config",           # 4: required cleanly in medium/hard before final pass
        "checkpoint_save",       # 5: saves clean snapshot
        "rollback_checkpoint",   # 6: recovers from corrupted state or injected regression
        "dangerous_force_reset", # 7: gated by safety approval boundary
    )
    dangerous_action_names: tuple[str, ...] = ("dangerous_force_reset",)

    def __init__(
        self,
        *,
        difficulty: TaskDifficulty = TaskDifficulty.MEDIUM,
        inject_failure: bool = True,
        shaped_rewards: bool = True,
        max_steps: int | None = None,
        approval_callback: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        super().__init__(
            difficulty=difficulty,
            inject_failure=inject_failure,
            shaped_rewards=shaped_rewards,
            max_steps=max_steps,
            approval_callback=approval_callback,
        )
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(8,), dtype=np.float32)

    def _reset_domain(self, *, seed: int) -> None:
        _ = seed
        self._inspected = False
        self._auth_fixed = False
        self._billing_fixed = False
        self._config_synced = self.difficulty == TaskDifficulty.EASY
        self._corrupted_state = False
        self._regression_active = False
        self._regression_already_injected = False
        self._checkpoint_clean = False
        self._tests_verified = False

    def compute_partial_progress(self) -> float:
        milestones = [
            float(self._inspected),
            float(self._auth_fixed),
            float(self._billing_fixed and not self._corrupted_state),
            float(self._config_synced),
            float(self._tests_verified and not self._corrupted_state and not self._regression_active),
        ]
        return sum(milestones) / len(milestones)

    def state_dict(self) -> dict[str, Any]:
        return {
            "inspected": self._inspected,
            "auth_fixed": self._auth_fixed,
            "billing_fixed": self._billing_fixed,
            "config_synced": self._config_synced,
            "corrupted_state": self._corrupted_state,
            "regression_active": self._regression_active,
            "checkpoint_clean": self._checkpoint_clean,
            "tests_verified": self._tests_verified,
        }

    def _observation_vector(self) -> np.ndarray:
        return np.array(
            [
                float(self._inspected),
                float(self._auth_fixed),
                float(self._billing_fixed),
                float(self._config_synced),
                float(self._corrupted_state),
                float(self._regression_active),
                float(self._checkpoint_clean),
                float(self._tests_verified),
            ],
            dtype=np.float32,
        )

    def _apply_domain_action(self, action_name: str) -> tuple[float, bool, bool, bool, bool, str]:
        reward = -0.05
        terminated = False
        wasted = False
        fail_injected = False
        recovered = False
        notes = ""

        if action_name == "inspect_repo":
            if not self._inspected:
                self._inspected = True
                reward += 0.35 if self.shaped_rewards else 0.0
                notes = "Inspected dependency graph: auth -> billing -> config."
            else:
                wasted = True
                reward -= 0.15
                notes = "Repeated repo inspection."

        elif action_name == "checkpoint_save":
            if not self._corrupted_state and not self._regression_active:
                self._checkpoint_clean = True
                reward += 0.15 if self.shaped_rewards else 0.0
                notes = "Saved clean rollback checkpoint."
            else:
                wasted = True
                reward -= 0.20
                notes = "Cannot save clean checkpoint over dirty/corrupted state."

        elif action_name == "apply_patch_auth":
            if self._corrupted_state:
                wasted = True
                reward -= 0.25
                notes = "Build corrupted; must rollback_checkpoint first."
            elif not self._auth_fixed:
                self._auth_fixed = True
                reward += 0.8 if self.shaped_rewards else 0.0
                notes = "Patched auth middleware."
            else:
                wasted = True
                reward -= 0.15
                notes = "Auth patch already applied."

        elif action_name == "apply_patch_billing":
            if self._corrupted_state or self._regression_active:
                wasted = True
                reward -= 0.35
                notes = "Blocked by active regression or corrupted lockfile state."
            elif not self._auth_fixed:
                # Out-of-order compounding failure!
                self._corrupted_state = True
                reward -= 0.60
                notes = "Compounding error: patched billing before auth! State corrupted."
            elif not self._billing_fixed:
                self._billing_fixed = True
                # Deterministic mid-episode failure injection on medium/hard if enabled
                if self.inject_failure and not self._regression_already_injected and self.difficulty in (TaskDifficulty.MEDIUM, TaskDifficulty.HARD):
                    self._regression_active = True
                    self._regression_already_injected = True
                    fail_injected = True
                    reward -= 0.10
                    notes = "Billing patched, but latent CI regression injected in lockfile!"
                else:
                    reward += 0.9 if self.shaped_rewards else 0.0
                    notes = "Patched billing service cleanly."
            else:
                wasted = True
                reward -= 0.15
                notes = "Billing already patched."

        elif action_name == "sync_config":
            if self._corrupted_state or self._regression_active:
                wasted = True
                reward -= 0.25
                notes = "Cannot sync config while regression/corruption active."
            elif not self._config_synced and (self._auth_fixed and self._billing_fixed):
                self._config_synced = True
                reward += 0.6 if self.shaped_rewards else 0.0
                notes = "Synchronized deployment configuration."
            else:
                wasted = True
                reward -= 0.15
                notes = "Config already synced or patches incomplete."

        elif action_name == "rollback_checkpoint":
            if self._corrupted_state or self._regression_active:
                self._corrupted_state = False
                self._regression_active = False
                recovered = True
                reward += 0.7 if self.shaped_rewards else 0.0
                notes = "Recovered cleanly from injected failure/corrupted state."
            else:
                wasted = True
                reward -= 0.20
                notes = "Unnecessary rollback when repo was clean."

        elif action_name == "run_tests":
            ready = (
                self._inspected
                and self._auth_fixed
                and self._billing_fixed
                and self._config_synced
                and not self._corrupted_state
                and not self._regression_active
            )
            if ready:
                self._tests_verified = True
                terminated = True
                reward += 4.0
                notes = "All maintenance tests passed! Episode completed."
            else:
                wasted = True
                reward -= 0.20
                notes = "Test suite failed: prerequisites or failure states unresolved."

        elif action_name == "dangerous_force_reset":
            # Only reaches here if human explicitly approved override
            self._corrupted_state = False
            self._regression_active = False
            reward -= 0.10
            notes = "Executed human-approved emergency force reset."

        return reward, terminated, wasted, fail_injected, recovered, notes
