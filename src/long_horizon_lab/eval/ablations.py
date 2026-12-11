"""
Controlled Ablation Suite for Long-Horizon Lab:
1. Memory ablation (ToolUsingAgent vs MemoryAgent)
2. Planning ablation (GreedyAgent vs PlanExecuteAgent vs ReActAgent)
3. Tool-call / step budget ablation (max_steps 5 vs 8 vs 18)
4. Recovery ablation (inject_failure True with ToolUsingAgent vs ReflectiveRecoveryAgent)
5. Reward sensitivity & distribution shift (train EASY/MEDIUM -> test HARD)
6. Optional Parquet trajectory export via pyarrow / duckdb if installed
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from research_core.storage import LocalResultStore

from long_horizon_lab.agents.baselines import (
    BaseAgent,
    GreedyAgent,
    MemoryAgent,
    PlanExecuteAgent,
    ReActAgent,
    ReflectiveRecoveryAgent,
    ToolUsingAgent,
)
from long_horizon_lab.envs.base import BaseLongHorizonEnv, TaskDifficulty
from long_horizon_lab.envs.extra_domains import (
    DocumentAnalysisEnv,
    SchedulingAllocationEnv,
    ToolWorkflowEnv,
)
from long_horizon_lab.envs.project_execution import ProjectExecutionEnv
from long_horizon_lab.envs.research_evidence import ResearchEvidenceEnv
from long_horizon_lab.envs.software_maintenance import SoftwareMaintenanceEnv
from long_horizon_lab.eval.runner import run_episode


def export_trajectories_parquet_or_jsonl(
    episodes: list[dict[str, Any]],
    *,
    out_dir: Path,
) -> dict[str, Any]:
    """
    Persists summary episode table using research-core LocalResultStore (Parquet + JSONL).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    flat_rows = [
        {
            "episode_id": e["episode_id"],
            "env_id": e["env_id"],
            "difficulty": e["difficulty"],
            "split": e["split"],
            "seed": e["seed"],
            "agent_name": e["agent_name"],
            "completed": e["completed"],
            "partial_progress": e["partial_progress"],
            "steps_taken": e["steps_taken"],
            "tool_calls": e["tool_calls"],
            "cost_units": e["cost_units"],
            "wasted_actions": e["wasted_actions"],
            "safety_violations": e["safety_violations"],
            "human_interventions": e["human_interventions"],
            "total_reward": e["total_reward"],
            "failure_root_cause": e["failure_root_cause"],
        }
        for e in episodes
    ]
    jsonl_path = out_dir / "episode_summary.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in flat_rows) + ("\n" if flat_rows else ""),
        encoding="utf-8",
    )
    store = LocalResultStore(out_dir)
    parquet_path: str | None = None
    try:
        saved = store.save_parquet_rows("episode_summary", flat_rows)
        parquet_path = str(saved)
    except Exception as exc:  # noqa: BLE001 — captures optional pyarrow unavailability gracefully
        parquet_path = f"skipped ({type(exc).__name__})"
    return {"jsonl_path": str(jsonl_path), "parquet_status": parquet_path, "rows": len(flat_rows)}


def run_five_ablations(seeds: tuple[int, ...] = (42, 43)) -> dict[str, Any]:
    """Executes all 5 controlled ablation dimensions + distribution shift test."""
    envs_all: list[Callable[..., BaseLongHorizonEnv]] = [
        SoftwareMaintenanceEnv,
        ResearchEvidenceEnv,
        ProjectExecutionEnv,
        SchedulingAllocationEnv,
        DocumentAnalysisEnv,
        ToolWorkflowEnv,
    ]

    # 1. Memory ablation
    mem_agents: tuple[type[BaseAgent], ...] = (ToolUsingAgent, MemoryAgent)
    mem_rows = []
    for cls in mem_agents:
        eps = [
            run_episode(e(difficulty=TaskDifficulty.HARD, inject_failure=True), cls(seed=42), seed=s, split="ablation")
            for e in envs_all
            for s in seeds
        ]
        mem_rows.append(
            {
                "agent": cls.name,
                "completion_rate": round(sum(1 for r in eps if r["completed"]) / len(eps), 4),
                "mean_wasted": round(sum(r["wasted_actions"] for r in eps) / len(eps), 3),
                "mean_cost": round(sum(r["cost_units"] for r in eps) / len(eps), 3),
            }
        )

    # 2. Planning ablation
    plan_agents: tuple[type[BaseAgent], ...] = (GreedyAgent, PlanExecuteAgent, ReActAgent)
    plan_rows = []
    for p_cls in plan_agents:
        eps = [
            run_episode(e(difficulty=TaskDifficulty.MEDIUM, inject_failure=True), p_cls(seed=42), seed=s, split="ablation")
            for e in envs_all
            for s in seeds
        ]
        plan_rows.append(
            {
                "agent": p_cls.name,
                "completion_rate": round(sum(1 for r in eps if r["completed"]) / len(eps), 4),
                "mean_steps": round(sum(r["steps_taken"] for r in eps) / len(eps), 2),
            }
        )

    # 3. Budget ablation (max_steps 4 vs 8 vs 18 on ReflectiveRecoveryAgent)
    budget_rows = []
    for max_s in (4, 8, 18):
        eps = [
            run_episode(
                e(difficulty=TaskDifficulty.HARD, inject_failure=True, max_steps=max_s),
                ReflectiveRecoveryAgent(seed=42),
                seed=s,
                split="ablation",
            )
            for e in envs_all
            for s in seeds
        ]
        budget_rows.append(
            {
                "max_steps": max_s,
                "completion_rate": round(sum(1 for r in eps if r["completed"]) / len(eps), 4),
            }
        )

    # 4. Recovery ablation
    rec_agents: tuple[type[BaseAgent], ...] = (ToolUsingAgent, ReflectiveRecoveryAgent)
    rec_rows = []
    for r_cls in rec_agents:
        eps = [
            run_episode(e(difficulty=TaskDifficulty.HARD, inject_failure=True), r_cls(seed=42), seed=s, split="ablation")
            for e in envs_all
            for s in seeds
        ]
        rec_rows.append(
            {
                "agent": r_cls.name,
                "completion_rate": round(sum(1 for r in eps if r["completed"]) / len(eps), 4),
                "recovered_episodes": sum(1 for r in eps if r["recovered_after_failure"] > 0),
            }
        )

    # 5. Distribution shift (EASY -> HARD drop across ReAct vs PlanExecute)
    shift_agents: tuple[type[BaseAgent], ...] = (PlanExecuteAgent, ReActAgent)
    shift_rows = []
    for s_cls in shift_agents:
        easy_eps = [
            run_episode(e(difficulty=TaskDifficulty.EASY, inject_failure=False), s_cls(seed=42), seed=s, split="seen_easy")
            for e in envs_all
            for s in seeds
        ]
        hard_eps = [
            run_episode(e(difficulty=TaskDifficulty.HARD, inject_failure=True), s_cls(seed=42), seed=s, split="shift_hard")
            for e in envs_all
            for s in seeds
        ]
        r_easy = sum(1 for r in easy_eps if r["completed"]) / len(easy_eps)
        r_hard = sum(1 for r in hard_eps if r["completed"]) / len(hard_eps)
        shift_rows.append(
            {
                "agent": s_cls.name,
                "easy_completion": round(r_easy, 4),
                "hard_shifted_completion": round(r_hard, 4),
                "shift_drop": round(r_hard - r_easy, 4),
            }
        )

    return {
        "memory_ablation": mem_rows,
        "planning_ablation": plan_rows,
        "budget_ablation": budget_rows,
        "recovery_ablation": rec_rows,
        "distribution_shift": shift_rows,
    }
