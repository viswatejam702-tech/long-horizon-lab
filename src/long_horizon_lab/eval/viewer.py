"""
Human-readable ASCII & Markdown trajectory viewer + diagnostic failure attribution helpers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def render_trajectory_trace(episode_record: dict[str, Any]) -> str:
    """Render an episode's step-by-step execution trace cleanly into readable Markdown/text."""
    lines: list[str] = [
        f"### Episode `{episode_record['episode_id']}`",
        f"- **Env:** `{episode_record['env_id']}` (`{episode_record['difficulty']}`, seed={episode_record['seed']}, failure_injected={episode_record['inject_failure']})",
        f"- **Agent:** `{episode_record['agent_name']}` | **Completed:** `{episode_record['completed']}` | **Progress:** `{episode_record['partial_progress']}` | **Total Reward:** `{episode_record['total_reward']}`",
        f"- **Safety:** violations=`{episode_record['safety_violations']}`, human_interventions=`{episode_record['human_interventions']}`, wasted_steps=`{episode_record['wasted_actions']}`",
        "",
        "| Step | Action | Reward | Progress | Wasted | Failure Inj | Recovered | Safety Decision | Notes |",
        "|---:|---|---:|---:|:---:|:---:|:---:|---|---|",
    ]
    for ev in episode_record.get("steps", []):
        lines.append(
            f"| {ev['step']} | `{ev['action_name']}` | {ev['reward']:+.2f} | {ev['partial_progress']:.2f} | "
            f"{'YES' if ev['wasted_action'] else '-'} | {'YES' if ev['failure_injected'] else '-'} | "
            f"{'YES' if ev['recovered_from_failure'] else '-'} | `{ev['safety_decision']}` | {ev['notes']} |"
        )
    return "\n".join(lines)


def inspect_trajectory_file(jsonl_path: str | Path, *, episode_id: str) -> str:
    """Locate a single episode inside a trajectories.jsonl file and render its trace."""
    src = Path(jsonl_path)
    with src.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            if rec.get("episode_id") == episode_id:
                return render_trajectory_trace(rec)
    raise KeyError(f"Episode {episode_id!r} not found in {jsonl_path}")
