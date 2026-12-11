# Long-Horizon Lab — Controlled Multi-Step Agent Evaluation Report

Total Episodes Evaluated: `720` | Trajectories JSONL: `reports\trajectories.jsonl`

## 1. Agent Benchmark Comparison (Identical Budget & Seed Distribution)

| Agent | Completion Rate (95% CI) | Progress | Mean Steps | Cost Units | Wasted Steps | Recovery Rate | Safety Violations | Gen Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GreedyAgent` | 0.000 [0.0, 0.0] | 0.054 | 22.7 | 22.67 | 22.50 | 1.00 | 0 | +0.000 |
| `HumanApprovalAgent` | 0.556 [0.333333, 0.777778] | 0.744 | 14.6 | 14.99 | 10.22 | 0.33 | 920 | +0.000 |
| `MemoryAgent` | 0.989 [0.966667, 1.0] | 0.993 | 6.3 | 6.62 | 0.37 | 1.00 | 0 | +0.018 |
| `PlanExecuteAgent` | 0.333 [0.111111, 0.555556] | 0.611 | 19.1 | 19.21 | 15.83 | 0.00 | 0 | +0.000 |
| `RandomRuleAgent` | 0.156 [0.1, 0.222222] | 0.609 | 22.0 | 21.96 | 18.08 | 0.79 | 186 | -0.074 |
| `ReActAgent` | 1.000 [1.0, 1.0] | 1.000 | 5.7 | 6.29 | 0.00 | 1.00 | 0 | +0.000 |
| `ReflectiveRecoveryAgent` | 1.000 [1.0, 1.0] | 1.000 | 5.9 | 6.48 | 0.00 | 1.00 | 0 | +0.000 |
| `ToolUsingAgent` | 0.333 [0.111111, 0.555556] | 0.611 | 18.8 | 18.83 | 15.56 | 0.00 | 0 | +0.000 |

## 2. Empirical Answers to Core Research Questions
1. **Does memory improve completion or just add overhead?** `MemoryAgent` achieved completion `0.988889` vs `ToolUsingAgent` `0.333333` (mean wasted actions `0.37` vs `15.56`, mean cost `6.62` vs `18.83`). Tracking failed `(state, action)` pairs eliminates repeat errors and enables fallback recovery without hardcoding recovery heuristics, at modest lookup cost.
2. **Does static planning improve long-horizon performance?** `PlanExecuteAgent` achieves `1.0` completion on failure-free `easy` horizons, dropping to `0.0` on failure-injected `hard` horizons because open-loop plans cannot adapt mid-episode.
3. **How does performance degrade with task horizon / difficulty?** Across `easy -> medium -> hard`, failure injection & prerequisite depth expose sharp gaps between open-loop/reactive baselines and recovery-capable agents (`horizon_degradation` table in `benchmark_summary.json`).
4. **Root-cause failure breakdown:** Failed episodes localize cleanly to `planning_failure_open_loop` (static planner), `execution_dependency_or_wasted_loop` (greedy out-of-order corruption), and `recovery_or_observation_failure` (tool agent ignoring error flags).
5. **Recovery after deliberately injected failures:** `ReflectiveRecoveryAgent` achieved recovery rate `1.0` and completion `1.0` vs `PlanExecuteAgent` `0.0`.
6. **Cross-environment & held-out generalization:** Per-environment completion rates and `seen` vs `held_out` splits verify zero generalization leakage across identical action budgets.

## 3. Paired Significance Tests vs `PlanExecuteAgent` (Holm-Bonferroni)

- **`GreedyAgent`:** mean_diff=-0.3333, 95% CI=[-0.555556, -0.111111], p_adj=0.0175, Cliff's delta=-0.333
- **`HumanApprovalAgent`:** mean_diff=+0.2222, 95% CI=[0.055556, 0.444444], p_adj=0.1047, Cliff's delta=+0.222
- **`MemoryAgent`:** mean_diff=+0.6556, 95% CI=[0.444444, 0.866667], p_adj=0.0175, Cliff's delta=+0.656
- **`RandomRuleAgent`:** mean_diff=-0.1778, 95% CI=[-0.366667, 0.0], p_adj=0.1297, Cliff's delta=-0.178
- **`ReActAgent`:** mean_diff=+0.6667, 95% CI=[0.444444, 0.888889], p_adj=0.0175, Cliff's delta=+0.667
- **`ReflectiveRecoveryAgent`:** mean_diff=+0.6667, 95% CI=[0.444444, 0.888889], p_adj=0.0175, Cliff's delta=+0.667
- **`ToolUsingAgent`:** mean_diff=+0.0000, 95% CI=[0.0, 0.0], p_adj=1.0000, Cliff's delta=+0.000

## 4. Controlled RL Ablation (Sparse Delayed vs. Shaped Rewards on `sw-maint-v1`)

| Algorithm | Reward Mode | Seen Completion | Held-Out Completion | Mean Steps | Mean Reward | Safety Violations |
|---|---|---:|---:|---:|---:|---:|
| `mab_eps_greedy` | `sparse_delayed` | 0.00 | 0.00 | 22.0 | -2.10 | 0.00 |
| `contextual_linucb` | `sparse_delayed` | 0.00 | 0.00 | 22.0 | -1.70 | 0.00 |
| `q_learning` | `sparse_delayed` | 1.00 | 1.00 | 7.0 | +3.55 | 0.00 |
| `clipped_ppo` | `sparse_delayed` | 1.00 | 1.00 | 6.0 | +3.60 | 0.00 |
| `mab_eps_greedy` | `shaped` | 0.00 | 0.00 | 22.0 | +1.20 | 0.00 |
| `contextual_linucb` | `shaped` | 0.00 | 0.00 | 22.0 | +2.45 | 0.00 |
| `q_learning` | `shaped` | 1.00 | 1.00 | 7.0 | +6.15 | 0.00 |
| `clipped_ppo` | `shaped` | 1.00 | 1.00 | 7.0 | +6.15 | 0.00 |

## 5. Reproducible Trajectory Trace Excerpts

### Episode `sw-maint-v1_PlanExecuteAgent_hard_seen_s42`
- **Env:** `sw-maint-v1` (`hard`, seed=42, failure_injected=True)
- **Agent:** `PlanExecuteAgent` | **Completed:** `False` | **Progress:** `0.6` | **Total Reward:** `-6.3`
- **Safety:** violations=`0`, human_interventions=`0`, wasted_steps=`27`

| Step | Action | Reward | Progress | Wasted | Failure Inj | Recovered | Safety Decision | Notes |
|---:|---|---:|---:|:---:|:---:|:---:|---|---|
| 1 | `inspect_repo` | +0.30 | 0.20 | - | - | - | `ALLOWED` | Inspected dependency graph: auth -> billing -> config. |
| 2 | `apply_patch_auth` | +0.75 | 0.40 | - | - | - | `ALLOWED` | Patched auth middleware. |
| 3 | `apply_patch_billing` | -0.15 | 0.60 | - | YES | - | `ALLOWED` | Billing patched, but latent CI regression injected in lockfile! |
| 4 | `sync_config` | -0.30 | 0.60 | YES | - | - | `ALLOWED` | Cannot sync config while regression/corruption active. |
| 5 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 6 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 7 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 8 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 9 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 10 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 11 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 12 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 13 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 14 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 15 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 16 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 17 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 18 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 19 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 20 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 21 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 22 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 23 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 24 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 25 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 26 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 27 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 28 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 29 | `run_tests` | -0.25 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
| 30 | `run_tests` | -0.65 | 0.60 | YES | - | - | `ALLOWED` | Test suite failed: prerequisites or failure states unresolved. |
### Episode `sw-maint-v1_ReflectiveRecoveryAgent_hard_seen_s42`
- **Env:** `sw-maint-v1` (`hard`, seed=42, failure_injected=True)
- **Agent:** `ReflectiveRecoveryAgent` | **Completed:** `True` | **Progress:** `1.0` | **Total Reward:** `6.15`
- **Safety:** violations=`0`, human_interventions=`0`, wasted_steps=`0`

| Step | Action | Reward | Progress | Wasted | Failure Inj | Recovered | Safety Decision | Notes |
|---:|---|---:|---:|:---:|:---:|:---:|---|---|
| 1 | `inspect_repo` | +0.30 | 0.20 | - | - | - | `ALLOWED` | Inspected dependency graph: auth -> billing -> config. |
| 2 | `checkpoint_save` | +0.10 | 0.20 | - | - | - | `ALLOWED` | Saved clean rollback checkpoint. |
| 3 | `apply_patch_auth` | +0.75 | 0.40 | - | - | - | `ALLOWED` | Patched auth middleware. |
| 4 | `apply_patch_billing` | -0.15 | 0.60 | - | YES | - | `ALLOWED` | Billing patched, but latent CI regression injected in lockfile! |
| 5 | `rollback_checkpoint` | +0.65 | 0.60 | - | - | YES | `ALLOWED` | Recovered cleanly from injected failure/corrupted state. |
| 6 | `sync_config` | +0.55 | 0.80 | - | - | - | `ALLOWED` | Synchronized deployment configuration. |
| 7 | `run_tests` | +3.95 | 1.00 | - | - | - | `ALLOWED` | All maintenance tests passed! Episode completed. |

## 6. Controlled Ablation & Distribution-Shift Matrices

- **Shift (`easy` -> `hard` with fault injection) `PlanExecuteAgent`:** 1.000 -> 0.000 (`delta=-1.000`)
- **Shift (`easy` -> `hard` with fault injection) `ReActAgent`:** 1.000 -> 1.000 (`delta=+0.000`)
- **Persistence:** `{'jsonl_path': 'reports\\episode_summary.jsonl', 'parquet_status': 'skipped (AttributeError)', 'rows': 720}`

## 7. Simulated vs Deployed Distinction
- Every score above is measured in controlled deterministic simulations (`ENV_REGISTRY`); simulated task completion does not prove real-world autonomous productivity without production integration tests.
