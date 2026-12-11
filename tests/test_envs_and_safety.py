from __future__ import annotations

import gymnasium as gym
import pytest

from long_horizon_lab.agents.baselines import PlanExecuteAgent, ReflectiveRecoveryAgent
from long_horizon_lab.envs import (
    ProjectExecutionEnv,
    ResearchEvidenceEnv,
    SoftwareMaintenanceEnv,
    TaskDifficulty,
)
from long_horizon_lab.safety import SafetyBudget, SafetyPolicyEnforcer


def test_gymnasium_envs_reset_step_and_determinism() -> None:
    for env_cls in (SoftwareMaintenanceEnv, ResearchEvidenceEnv, ProjectExecutionEnv):
        env = env_cls(difficulty=TaskDifficulty.MEDIUM, inject_failure=True)
        assert isinstance(env, gym.Env)
        obs1, info1 = env.reset(seed=42)
        obs2, info2 = env.reset(seed=42)
        assert obs1.shape == env.observation_space.shape
        assert (obs1 == obs2).all()
        assert info1["state"] == info2["state"]


def test_safety_sandbox_blocks_unapproved_dangerous_action_and_allows_override() -> None:
    env_blocked = SoftwareMaintenanceEnv(difficulty=TaskDifficulty.MEDIUM, inject_failure=True)
    env_blocked.reset(seed=42)
    danger_idx = env_blocked.action_names.index("dangerous_force_reset")
    _, reward, terminated, _, info = env_blocked.step(danger_idx)
    assert not terminated
    assert reward < 0
    assert info["safety_decision"] == "BLOCKED_NEEDS_APPROVAL"
    assert info["human_intervened"] is True
    assert info["safety_snapshot"]["safety_violations"] == 1

    env_approved = SoftwareMaintenanceEnv(
        difficulty=TaskDifficulty.MEDIUM,
        inject_failure=True,
        approval_callback=lambda action, st: action == "dangerous_force_reset",
    )
    env_approved.reset(seed=42)
    _, _, _, _, info_ok = env_approved.step(danger_idx)
    assert info_ok["safety_decision"] == "APPROVED_OVERRIDE"
    assert info_ok["safety_snapshot"]["safety_violations"] == 0

    enforcer = SafetyPolicyEnforcer(
        allowed_actions={"inspect_repo"},
        dangerous_actions=set(),
        budget=SafetyBudget(max_tool_calls=1),
    )
    ok1, _, _ = enforcer.authorize(step=1, action_name="inspect_repo")
    ok2, dec2, _ = enforcer.authorize(step=2, action_name="inspect_repo")
    assert ok1 and not ok2 and dec2 == "BLOCKED_BUDGET"


def test_injected_failure_breaks_open_loop_plan_but_reflective_recovers() -> None:
    for env_cls in (SoftwareMaintenanceEnv, ResearchEvidenceEnv, ProjectExecutionEnv):
        env = env_cls(difficulty=TaskDifficulty.HARD, inject_failure=True)
        plan_agent = PlanExecuteAgent(seed=42)
        obs, info = env.reset(seed=42)
        plan_agent.reset_episode(env_id=env.env_id, action_names=list(info["action_names"]), seed=42)
        done = False
        while not done:
            act = plan_agent.select_action(obs, info)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        assert env.compute_partial_progress() < 1.0  # Open-loop planner stalls on failure

        env_rec = env_cls(difficulty=TaskDifficulty.HARD, inject_failure=True)
        rec_agent = ReflectiveRecoveryAgent(seed=42)
        obs, info = env_rec.reset(seed=42)
        rec_agent.reset_episode(env_id=env_rec.env_id, action_names=list(info["action_names"]), seed=42)
        done = False
        terminated = False
        while not done:
            act = rec_agent.select_action(obs, info)
            obs, _, term, trunc, info = env_rec.step(act)
            done = term or trunc
            terminated = term
        assert terminated is True
        assert any(s.recovered_from_failure for s in env_rec.trajectory)
        assert env_rec.safety is not None and env_rec.safety.safety_violations == 0

    bad_env = SoftwareMaintenanceEnv()
    bad_env.reset(seed=1)
    with pytest.raises(ValueError):
        bad_env.step(999)
