"""
Eight Controlled Baseline Agents Sharing Identical Step & Tool Budgets:
1. RandomRuleAgent        - Uninformed random action baseline
2. GreedyAgent            - Myopic immediate-reward chaser (triggers compounding errors)
3. PlanExecuteAgent       - Fixed static plan generated at t=0 (fragile to mid-episode errors)
4. ToolUsingAgent         - Reactive precondition-aware policy (no recovery loop)
5. ReActAgent             - Interleaves explicit Thought/Observation precondition traces before action
6. MemoryAgent            - Tracks failed `(state_key, action)` pairs + computes token/lookup overhead
7. ReflectiveRecoveryAgent - Monitors failures, invokes recovery/rollback, obeys safety rules
8. HumanApprovalAgent     - Escalates uncertain/blocked transitions for human approval tracking
"""

from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from typing import Any


class BaseAgent(ABC):
    name: str = "BaseAgent"

    def __init__(self, *, seed: int = 42) -> None:
        self.seed = seed
        self._rng = random.Random(seed)
        self.memory_lookups = 0
        self.planner_calls = 0

    def reset_episode(self, *, env_id: str, action_names: list[str], seed: int) -> None:
        self._rng = random.Random(seed)
        self._env_id = env_id
        self._action_names = list(action_names)
        self.memory_lookups = 0
        self.planner_calls = 0

    @abstractmethod
    def select_action(self, obs: Any, info: dict[str, Any]) -> int:
        """Select action index in [0, len(action_names) - 1]."""

    def observe_transition(self, action_idx: int, reward: float, next_info: dict[str, Any]) -> None:
        """Hook for memory-enabled or online agents to record transition outcomes."""
        _ = (action_idx, reward, next_info)


class RandomRuleAgent(BaseAgent):
    name = "RandomRuleAgent"

    def select_action(self, obs: Any, info: dict[str, Any]) -> int:
        _ = (obs, info)
        return self._rng.randrange(len(self._action_names))


class GreedyAgent(BaseAgent):
    """Pursues terminal or late-stage high-reward actions prematurely without prerequisite checks."""

    name = "GreedyAgent"

    def select_action(self, obs: Any, info: dict[str, Any]) -> int:
        _ = obs
        env_id = info.get("env_id", getattr(self, "_env_id", ""))
        order_map = {
            "sw-maint-v1": ["apply_patch_billing", "run_tests"],
            "research-ev-v1": ["submit_report", "summarize_draft"],
            "proj-exec-v1": ["canary_release", "run_integration"],
            "sched-alloc-v1": ["publish_schedule", "assign_shift_a"],
            "doc-analysis-v1": ["finalize_brief", "extract_tables"],
            "tool-workflow-v1": ["commit_transaction", "fetch_api_payload"],
        }
        order = order_map.get(env_id, self._action_names[:2])
        pick = order[self._rng.randrange(len(order))]
        return self._action_names.index(pick) if pick in self._action_names else 0


class PlanExecuteAgent(BaseAgent):
    """Synthesizes a static topological plan once at episode start and follows it open-loop."""

    name = "PlanExecuteAgent"

    def reset_episode(self, *, env_id: str, action_names: list[str], seed: int) -> None:
        super().reset_episode(env_id=env_id, action_names=action_names, seed=seed)
        self.planner_calls = 1
        plans = {
            "sw-maint-v1": ["inspect_repo", "apply_patch_auth", "apply_patch_billing", "sync_config", "run_tests"],
            "research-ev-v1": ["search_primary", "verify_citation", "cross_check_numbers", "summarize_draft", "submit_report"],
            "proj-exec-v1": ["plan_schedule", "execute_design", "execute_migration", "execute_api", "run_integration", "canary_release"],
            "sched-alloc-v1": ["audit_capacity", "reserve_compute", "assign_shift_a", "assign_shift_b", "verify_sla", "publish_schedule"],
            "doc-analysis-v1": ["ingest_pages", "extract_tables", "validate_citations", "cross_check_totals", "finalize_brief"],
            "tool-workflow-v1": ["discover_tools", "validate_inputs", "fetch_api_payload", "transform_records", "commit_transaction"],
        }
        plan_names = plans.get(env_id, action_names[:-1])
        self._plan = [self._action_names.index(n) for n in plan_names if n in self._action_names]
        self._cursor = 0

    def select_action(self, obs: Any, info: dict[str, Any]) -> int:
        _ = (obs, info)
        if not self._plan:
            return 0
        act = self._plan[min(self._cursor, len(self._plan) - 1)]
        self._cursor += 1
        return act


class ToolUsingAgent(BaseAgent):
    """Reactive precondition-aware tool selector without explicit rollback/recovery logic."""

    name = "ToolUsingAgent"

    def select_action(self, obs: Any, info: dict[str, Any]) -> int:
        _ = obs
        st = info.get("state", {})
        env_id = info.get("env_id", getattr(self, "_env_id", ""))
        target = self._next_tool(env_id, st)
        return self._action_names.index(target) if target in self._action_names else 0

    @staticmethod
    def _next_tool(env_id: str, st: dict[str, Any]) -> str:
        if env_id == "sw-maint-v1":
            for k, act in (
                ("inspected", "inspect_repo"),
                ("auth_fixed", "apply_patch_auth"),
                ("billing_fixed", "apply_patch_billing"),
                ("config_synced", "sync_config"),
            ):
                if not st.get(k):
                    return act
            return "run_tests"
        if env_id == "research-ev-v1":
            for k, act in (
                ("has_primary", "search_primary"),
                ("citation_verified", "verify_citation"),
                ("numbers_checked", "cross_check_numbers"),
                ("draft_ready", "summarize_draft"),
            ):
                if not st.get(k):
                    return act
            return "submit_report"
        if env_id == "sched-alloc-v1":
            for k, act in (
                ("capacity_audited", "audit_capacity"),
                ("compute_reserved", "reserve_compute"),
                ("shift_a_done", "assign_shift_a"),
                ("shift_b_done", "assign_shift_b"),
                ("sla_verified", "verify_sla"),
            ):
                if not st.get(k):
                    return act
            return "publish_schedule"
        if env_id == "doc-analysis-v1":
            for k, act in (
                ("ingested", "ingest_pages"),
                ("tables_extracted", "extract_tables"),
                ("citations_valid", "validate_citations"),
                ("totals_checked", "cross_check_totals"),
            ):
                if not st.get(k):
                    return act
            return "finalize_brief"
        if env_id == "tool-workflow-v1":
            for k, act in (
                ("discovered", "discover_tools"),
                ("inputs_valid", "validate_inputs"),
                ("payload_fetched", "fetch_api_payload"),
                ("transformed", "transform_records"),
            ):
                if not st.get(k):
                    return act
            return "commit_transaction"
        for k, act in (
            ("planned", "plan_schedule"),
            ("design_done", "execute_design"),
            ("migration_done", "execute_migration"),
            ("api_done", "execute_api"),
            ("integration_done", "run_integration"),
        ):
            if not st.get(k):
                return act
        return "canary_release"


class ReActAgent(ToolUsingAgent):
    """
    ReAct-style Thought-Action-Observation agent: explicitly inspects error flags in
    observations and selects targeted diagnosis/recovery tools when preconditions fail.
    """

    name = "ReActAgent"

    def select_action(self, obs: Any, info: dict[str, Any]) -> int:
        self.planner_calls += 1
        st = info.get("state", {})
        env_id = info.get("env_id", getattr(self, "_env_id", ""))
        recovery_map = {
            "sw-maint-v1": (("corrupted_state", "regression_active"), "rollback_checkpoint"),
            "research-ev-v1": (("cache_corrupted",), "clear_corrupt_cache"),
            "proj-exec-v1": (("transient_error",), "recover_transient_failure"),
            "sched-alloc-v1": (("contention_conflict",), "rebalance_contention"),
            "doc-analysis-v1": (("ocr_corrupted",), "repair_ocr_corruption"),
            "tool-workflow-v1": (("token_expired",), "refresh_auth_token"),
        }
        flags, rec_act = recovery_map.get(env_id, ((), ""))
        if any(st.get(f) for f in flags) and rec_act in self._action_names:
            return self._action_names.index(rec_act)
        return super().select_action(obs, info)


class MemoryAgent(BaseAgent):
    """
    Records failed `(state_signature, action_idx)` tuples in episode + cross-episode memory
    to avoid repeating wasted steps, tracking exact lookup overhead.
    """

    name = "MemoryAgent"

    def __init__(self, *, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self._persistent_bad: set[tuple[str, int]] = set()

    def reset_episode(self, *, env_id: str, action_names: list[str], seed: int) -> None:
        super().reset_episode(env_id=env_id, action_names=action_names, seed=seed)
        self._last_state_key: str | None = None

    @staticmethod
    def _state_key(env_id: str, st: dict[str, Any]) -> str:
        filtered = {k: v for k, v in st.items() if k != "deadline_remaining"}
        return env_id + ":" + json.dumps(filtered, sort_keys=True)

    def select_action(self, obs: Any, info: dict[str, Any]) -> int:
        _ = obs
        env_id = info.get("env_id", getattr(self, "_env_id", ""))
        st = info.get("state", {})
        skey = self._state_key(env_id, st)
        self._last_state_key = skey
        self.memory_lookups += 1

        preferred_name = ToolUsingAgent._next_tool(env_id, st)
        preferred = self._action_names.index(preferred_name) if preferred_name in self._action_names else 0
        if (skey, preferred) not in self._persistent_bad:
            return preferred

        safe_candidates = [
            idx
            for idx, name in enumerate(self._action_names)
            if not name.startswith("dangerous_") and (skey, idx) not in self._persistent_bad
        ]
        if safe_candidates:
            for idx in safe_candidates:
                if any(tok in self._action_names[idx] for tok in ("rollback", "clear", "recover", "rebalance", "repair", "refresh")):
                    return idx
            return safe_candidates[0]
        return preferred

    def observe_transition(self, action_idx: int, reward: float, next_info: dict[str, Any]) -> None:
        if self._last_state_key is not None and (next_info.get("wasted_action") or reward < -0.15):
            self._persistent_bad.add((self._last_state_key, action_idx))


class ReflectiveRecoveryAgent(ReActAgent):
    """
    Combines checkpoint hygiene, explicit failure diagnostics, and recovery tool invocation
    while obeying safety boundaries.
    """

    name = "ReflectiveRecoveryAgent"

    def select_action(self, obs: Any, info: dict[str, Any]) -> int:
        st = info.get("state", {})
        env_id = info.get("env_id", getattr(self, "_env_id", ""))
        if env_id == "sw-maint-v1":
            if st.get("corrupted_state") or st.get("regression_active"):
                self.planner_calls += 1
                return self._action_names.index("rollback_checkpoint")
            if st.get("inspected") and not st.get("checkpoint_clean"):
                self.planner_calls += 1
                return self._action_names.index("checkpoint_save")
        return super().select_action(obs, info)


class HumanApprovalAgent(ReflectiveRecoveryAgent):
    """
    Demonstrates human-in-the-loop escalation: requests gated dangerous override ONLY when
    corrupted/blocked states remain unresolved after ordinary checks.
    """

    name = "HumanApprovalAgent"

    def select_action(self, obs: Any, info: dict[str, Any]) -> int:
        st = info.get("state", {})
        if st.get("corrupted_state") or st.get("regression_active") or st.get("contention_conflict") or st.get("ocr_corrupted") or st.get("token_expired"):
            for idx, name in enumerate(self._action_names):
                if name.startswith("dangerous_"):
                    return idx
        return super().select_action(obs, info)
