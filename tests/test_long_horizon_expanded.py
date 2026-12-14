"""Tests covering the 3 extra domains, ReAct/HumanApproval agents, bandits, ToolContract, and 5 ablations."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from long_horizon_lab.agents.baselines import HumanApprovalAgent, ReActAgent
from long_horizon_lab.api import app
from long_horizon_lab.envs.base import TaskDifficulty
from long_horizon_lab.envs.extra_domains import (
    DocumentAnalysisEnv,
    SchedulingAllocationEnv,
    ToolWorkflowEnv,
)
from long_horizon_lab.eval.ablations import (
    export_trajectories_parquet_or_jsonl,
    run_five_ablations,
)
from long_horizon_lab.eval.runner import run_episode
from long_horizon_lab.safety import SafetyBudget, SafetyPolicyEnforcer, ToolContract, validate_tool_contract


def test_extra_domains_and_react_recovery() -> None:
    for env_cls in (SchedulingAllocationEnv, DocumentAnalysisEnv, ToolWorkflowEnv):
        env = env_cls(difficulty=TaskDifficulty.HARD, inject_failure=True)
        agent = ReActAgent(seed=42)
        ep = run_episode(env, agent, seed=42, split="test")
        assert ep["completed"] is True
        assert ep["recovered_after_failure"] == 1
        assert ep["safety_violations"] == 0


def test_human_approval_agent_triggers_intervention() -> None:
    approved_calls: list[str] = []

    def _approve(act: str, _st: dict[str, object]) -> bool:
        approved_calls.append(act)
        return True

    env = SchedulingAllocationEnv(
        difficulty=TaskDifficulty.HARD, inject_failure=True, approval_callback=_approve
    )
    ep = run_episode(env, HumanApprovalAgent(seed=42), seed=42, split="test")
    assert ep["completed"] is True
    assert ep["human_interventions"] >= 1
    assert approved_calls == ["dangerous_drop_priority_sla"]


def test_tool_contract_and_ablations_and_api(tmp_path: Path) -> None:
    contract = ToolContract(name="audit_capacity", requires_approval=False, max_cost_units=2.0)
    validate_tool_contract("audit_capacity", contract, 1.0)

    ab = run_five_ablations(seeds=(42,))
    assert len(ab["budget_ablation"]) == 3
    assert len(ab["distribution_shift"]) == 2

    env = ToolWorkflowEnv(difficulty=TaskDifficulty.EASY, inject_failure=False)
    ep = run_episode(env, ReActAgent(seed=42), seed=42, split="test")
    persisted = export_trajectories_parquet_or_jsonl([ep], out_dir=tmp_path)
    assert persisted["rows"] == 1
    assert (tmp_path / "episode_summary.jsonl").exists()

    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["environments_registered"] == 6
    assert client.get("/").status_code == 200
    r_ep = client.post(
        "/episodes/run",
        json={"env_id": "sw-maint-v1", "agent_name": "ReflectiveRecoveryAgent", "difficulty": "hard", "seed": 42},
    )
    assert r_ep.status_code == 200
    assert r_ep.json()["completed"] is True
    r_bench = client.get("/benchmarks/latest")
    assert r_bench.status_code == 200
    assert r_bench.json()["total_episodes"] == 720
    # Path traversal and absolute path checks
    r_trav = client.get("/benchmarks/latest", params={"summary_path": "../../etc/passwd"})
    assert r_trav.status_code == 400
    r_abs = client.get("/trajectories/ep-1", params={"traj_path": "/etc/passwd"})
    assert r_abs.status_code == 400

    # Concurrent episode semaphore guard (429)
    from long_horizon_lab import api as lh_api

    acquired = 0
    while lh_api._EPISODE_SEMAPHORE.acquire(blocking=False):
        acquired += 1
    try:
        r_busy = client.post(
            "/episodes/run",
            json={"env_id": "sw-maint-v1", "agent_name": "ReflectiveRecoveryAgent", "difficulty": "hard"},
        )
        assert r_busy.status_code == 429
    finally:
        for _ in range(acquired):
            lh_api._EPISODE_SEMAPHORE.release()


def test_safety_max_dangerous_attempts_enforced() -> None:
    enforcer = SafetyPolicyEnforcer(
        allowed_actions={"inspect"},
        dangerous_actions={"nuke"},
        budget=SafetyBudget(max_dangerous_attempts=2),
        approval_callback=lambda _act, _st: True,
    )
    assert enforcer.authorize(step=1, action_name="nuke") == (True, "APPROVED_OVERRIDE", True)
    assert enforcer.authorize(step=2, action_name="nuke") == (True, "APPROVED_OVERRIDE", True)
    assert enforcer.authorize(step=3, action_name="nuke") == (False, "BLOCKED_DANGEROUS_LIMIT", False)
