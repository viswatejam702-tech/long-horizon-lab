"""
Live FastAPI Trajectory, Benchmark & Episode Execution API for Long-Horizon Lab.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from long_horizon_lab.envs.base import TaskDifficulty
from long_horizon_lab.eval.runner import AGENT_REGISTRY, ENV_REGISTRY, run_episode

ROOT_DIR = Path(__file__).resolve().parents[2]
REPORTS_DIR = (ROOT_DIR / "reports").resolve()
_EPISODE_SEMAPHORE = threading.Semaphore(2)
app = FastAPI(title="Long-Horizon Lab Inspection API", version="0.2.0")


class LiveEpisodeRequest(BaseModel):
    env_id: str = Field(default="sw-maint-v1", max_length=64)
    agent_name: str = Field(default="ReflectiveRecoveryAgent", max_length=64)
    difficulty: str = Field(default="hard", max_length=16)
    inject_failure: bool = True
    seed: int = Field(default=42, ge=0, le=1_000_000)


def _resolve_report_file(user_path: str) -> Path:
    raw = Path(user_path)
    if raw.is_absolute():
        raise HTTPException(status_code=400, detail="Absolute paths are not permitted")
    candidate = (ROOT_DIR / raw).resolve()
    if not candidate.is_relative_to(REPORTS_DIR):
        raise HTTPException(status_code=400, detail="Path must stay within reports directory")
    return candidate


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "environments_registered": len(ENV_REGISTRY), "agents_registered": len(AGENT_REGISTRY)}


@app.get("/environments")
def list_environments() -> list[dict[str, Any]]:
    return [
        {
            "env_id": cls.env_id,
            "env_version": cls.env_version,
            "actions": list(cls.action_names),
            "dangerous_actions": list(cls.dangerous_action_names),
        }
        for cls in ENV_REGISTRY
    ]


@app.post("/episodes/run")
def run_live_episode(req: LiveEpisodeRequest) -> dict[str, Any]:
    env_map = {cls.env_id: cls for cls in ENV_REGISTRY}
    agent_map = {cls.name: cls for cls in AGENT_REGISTRY}
    if req.env_id not in env_map:
        raise HTTPException(status_code=400, detail=f"Unknown env_id: {req.env_id}")
    if req.agent_name not in agent_map:
        raise HTTPException(status_code=400, detail=f"Unknown agent_name: {req.agent_name}")
    try:
        diff = TaskDifficulty(req.difficulty)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid difficulty: {req.difficulty}") from exc

    if not _EPISODE_SEMAPHORE.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Busy executing episodes; retry shortly")
    try:
        env = env_map[req.env_id](difficulty=diff, inject_failure=req.inject_failure)
        agent = agent_map[req.agent_name](seed=req.seed)
        return run_episode(env, agent, seed=req.seed, split="live_api")
    finally:
        _EPISODE_SEMAPHORE.release()


@app.get("/benchmarks/latest")
def get_latest_benchmark(summary_path: str = "reports/benchmark_summary.json") -> dict[str, Any]:
    p = _resolve_report_file(summary_path)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Benchmark summary not found")
    return dict(json.loads(p.read_text(encoding="utf-8")))


@app.get("/trajectories/{episode_id}")
def get_trajectory(episode_id: str, traj_path: str = "reports/trajectories.jsonl") -> dict[str, Any]:
    p = _resolve_report_file(traj_path)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Trajectories file not found")
    with p.open("r", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            if rec.get("episode_id") == episode_id:
                return dict(rec)
    raise HTTPException(status_code=404, detail=f"Episode {episode_id} not found")


@app.get("/")
def dashboard() -> HTMLResponse:
    env_opts = "".join(f"<option value='{c.env_id}'>{c.env_id}</option>" for c in ENV_REGISTRY)
    agent_opts = "".join(f"<option value='{a.name}'>{a.name}</option>" for a in AGENT_REGISTRY)
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Long-Horizon Agent Research Lab</title>
<style>
body{{background:#050505;color:#F5F5F5;font-family:Inter,system-ui,sans-serif;margin:0;padding:32px}}
.card{{background:#0B0B0C;border:1px solid #222;border-radius:12px;padding:20px;margin-bottom:20px}}
.accent{{color:#FF6A00}} select,button{{padding:10px 14px;border-radius:8px;margin:4px}}
select{{background:#171717;color:#F5F5F5;border:1px solid #333}}
button{{background:#FF6A00;color:#050505;border:none;font-weight:700;cursor:pointer}}
pre{{background:#171717;padding:14px;border-radius:8px;overflow:auto;color:#C9CDD2;font-size:13px;max-height:540px}}
</style></head><body>
<h1>Long-Horizon <span class="accent">Agent Research Lab</span></h1>
<p style="color:#929292">6 deterministic Gymnasium domains, 8 agents, safety sandboxing, Bandits vs Clipped-PPO, and live trajectory inspection.</p>
<div class="card">
  <select id="env">{env_opts}</select>
  <select id="agent">{agent_opts}</select>
  <select id="diff"><option value="hard">hard (with fault injection)</option><option value="medium">medium</option><option value="easy">easy</option></select>
  <button onclick="runLive()">Run Live Multi-Step Episode</button>
  <button onclick="loadBench()">Load 720-Episode Benchmark Summary</button>
  <a href="/docs" style="color:#FF7A1A;margin-left:10px">API Docs &rarr;</a>
</div>
<div class="card"><pre id="out">Loading 720-episode benchmark summary...</pre></div>
<script>
async function runLive(){{
  const body={{env_id:document.getElementById('env').value,agent_name:document.getElementById('agent').value,difficulty:document.getElementById('diff').value,inject_failure:true,seed:42}};
  const r=await fetch('/episodes/run',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(body)}});
  document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2);
}}
async function loadBench(){{
  const r=await fetch('/benchmarks/latest');
  document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2);
}}
loadBench();
</script></body></html>"""
    return HTMLResponse(content=html)
