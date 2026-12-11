from __future__ import annotations

import json
from pathlib import Path

from long_horizon_lab.cli import main as lhl_cli
from long_horizon_lab.envs.base import TaskDifficulty
from long_horizon_lab.eval.runner import (
    AGENT_REGISTRY,
    ENV_REGISTRY,
    BenchmarkConfig,
    run_controlled_benchmark,
    write_long_horizon_report,
)
from long_horizon_lab.eval.viewer import inspect_trajectory_file


def test_controlled_benchmark_rl_ablation_and_cli(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "lhl_out"
    cfg = BenchmarkConfig(
        seen_seeds=(42, 43),
        held_out_seeds=(101,),
        difficulties=(TaskDifficulty.EASY, TaskDifficulty.HARD),
        rl_train_episodes=80,
        run_rl_ablation=True,
    )
    summary = run_controlled_benchmark(cfg, out_dir=out_dir)
    expected_total = len(AGENT_REGISTRY) * len(ENV_REGISTRY) * 2 * 3  # 8 agents * 6 envs * 2 diffs * 3 seeds = 288
    assert summary["total_episodes"] == expected_total

    agents = summary["agent_summaries"]
    assert agents["ReflectiveRecoveryAgent"]["completion_rate"] == 1.0
    assert agents["ReflectiveRecoveryAgent"]["completion_rate"] > agents["PlanExecuteAgent"]["completion_rate"]
    assert agents["PlanExecuteAgent"]["completion_rate"] > agents["GreedyAgent"]["completion_rate"]
    assert agents["MemoryAgent"]["completion_rate"] >= agents["ToolUsingAgent"]["completion_rate"]
    assert summary["horizon_degradation"]["PlanExecuteAgent"]["easy"] == 1.0
    assert summary["horizon_degradation"]["PlanExecuteAgent"]["hard"] == 0.0

    # Shaped reward RL ablation compares MAB, Contextual LinUCB, Q-learning, and Clipped-PPO (sparse vs shaped = 8 runs)
    rl_runs = summary["rl_ablation"]["runs"]
    assert len(rl_runs) == 8
    shaped_ppo = next(r for r in rl_runs if r["algorithm"] == "clipped_ppo" and r["reward_mode"] == "shaped")
    assert shaped_ppo["seen_completion_rate"] >= 0.0

    report_path = write_long_horizon_report(summary, out_path=out_dir / "LONG_HORIZON_REPORT.md")
    text = report_path.read_text(encoding="utf-8")
    assert "ReflectiveRecoveryAgent" in text
    assert "Controlled RL Ablation" in text

    trace = inspect_trajectory_file(
        out_dir / "trajectories.jsonl",
        episode_id="sw-maint-v1_ReflectiveRecoveryAgent_hard_held_out_s101",
    )
    assert "rollback_checkpoint" in trace

    # Verify CLI inspect-trajectory works
    rc = lhl_cli(
        [
            "inspect-trajectory",
            "--run",
            str(out_dir / "trajectories.jsonl"),
            "--episode-id",
            "sw-maint-v1_PlanExecuteAgent_hard_seen_s42",
        ]
    )
    assert rc == 0
    cli_out = capsys.readouterr().out
    assert "sw-maint-v1_PlanExecuteAgent_hard_seen_s42" in cli_out
    assert json.loads((out_dir / "benchmark_summary.json").read_text(encoding="utf-8"))["total_episodes"] == 288
