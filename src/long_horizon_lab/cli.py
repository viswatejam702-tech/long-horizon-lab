"""CLI interface for long-horizon-lab benchmarks and trajectory inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from long_horizon_lab.eval.runner import (
    BenchmarkConfig,
    run_controlled_benchmark,
    write_long_horizon_report,
)
from long_horizon_lab.eval.viewer import inspect_trajectory_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lhl", description="Long-Horizon Lab CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run-benchmark", help="Execute controlled benchmark suite across environments and agents")
    p_run.add_argument("--out-dir", type=str, default="reports")
    p_run.add_argument("--no-rl", action="store_true")
    p_run.add_argument("--rl-episodes", type=int, default=120)

    p_view = sub.add_parser("inspect-trajectory", help="Render an episode trace from trajectories.jsonl")
    p_view.add_argument("--run", required=True, type=str)
    p_view.add_argument("--episode-id", required=True, type=str)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run-benchmark":
        cfg = BenchmarkConfig(run_rl_ablation=not args.no_rl, rl_train_episodes=int(args.rl_episodes))
        summary = run_controlled_benchmark(cfg, out_dir=args.out_dir)
        rep = write_long_horizon_report(summary, out_path=Path(args.out_dir) / "LONG_HORIZON_REPORT.md")
        print(
            json.dumps(
                {
                    "total_episodes": summary["total_episodes"],
                    "report_path": str(rep),
                    "agent_completion_rates": {k: v["completion_rate"] for k, v in summary["agent_summaries"].items()},
                },
                indent=2,
            )
        )
        return 0
    if args.command == "inspect-trajectory":
        print(inspect_trajectory_file(args.run, episode_id=args.episode_id))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
