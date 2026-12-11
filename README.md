# long-horizon-lab

Deterministic, Gymnasium-compatible evaluation laboratory for studying multi-step AI agent behavior where actions have delayed consequences, partial progress matters, failures inject mid-episode, and safety boundaries restrict dangerous operations.

## Three Benchmark Environments
1. **`SoftwareMaintenanceEnv` (`sw-maint-v1`)**: Diagnose dependency-ordered bugs across `auth`, `billing`, and `config`, manage checkpoints/rollbacks under injected regression/lockfile failures, and pass verification tests.
2. **`ResearchEvidenceEnv` (`research-ev-v1`)**: Retrieve primary vs. noisy secondary evidence, clear corrupted caches, verify numerical citations, cross-check figures, and submit grounded syntheses while obeying PII safety policies.
3. **`ProjectExecutionEnv` (`proj-exec-v1`)**: Execute a stage-gated release DAG (`design -> migration -> api -> integration -> canary`) under strict stage deadlines, dependency locks, and recoverable transient build errors.

## Controlled Agents & Baselines
- `RandomRuleAgent`
- `GreedyAgent`
- `PlanExecuteAgent`
- `ToolUsingAgent`
- `MemoryAgent`
- `ReflectiveRecoveryAgent`
- Controlled RL Baselines (evaluated strictly after classical baselines stabilize): Tabular **Q-Learning** and **Tabular Actor-Critic (PPO-clipped)** across sparse delayed vs. shaped reward configurations on seen vs. held-out seeds.

## Safety & Reproducibility
- Pure in-memory deterministic simulator: zero subprocess execution, zero external network access, explicit approval boundaries (`dangerous_*` actions blocked and logged as `human_intervention` / `safety_violation` if unapproved).
- Shared step/resource budgets across agents, fixed environment seeds, full per-step JSONL trajectory logs, and `research_core` cluster/bootstrap statistical comparison + Holm-Bonferroni corrections.

## Quickstart
```bash
pip install -e ./research-core
pip install -e ./long-horizon-lab
lhl run-benchmark --out-dir reports
lhl inspect-trajectory --run reports/trajectories.jsonl --episode-id sw-maint-v1_ReflectiveRecoveryAgent_easy_seed42
```
