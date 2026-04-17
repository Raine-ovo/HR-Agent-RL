from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from hr_agent_rl.core.schema import HEAD_NAMES


@dataclass(slots=True)
class PolicyUpdateConfig:
    learning_rate: float = 0.2
    advantage_scale: float = 1.0
    kl_regularization: float = 0.05
    clip_range: float = 1.5
    min_advantage: float = -2.0
    max_advantage: float = 2.0


class AdvantageWeightedPolicy:
    def __init__(self, config: PolicyUpdateConfig | None = None) -> None:
        self.config = config or PolicyUpdateConfig()
        self.preference_table: dict[str, float] = {}
        self.visit_counts: dict[str, int] = {}
        self.state_action_scores: dict[str, dict[str, float]] = {}

    def update(self, state_key: str, action: str, advantage: float) -> float:
        clipped_advantage = max(self.config.min_advantage, min(self.config.max_advantage, advantage))
        key = f"{state_key}::{action}"
        prior = self.preference_table.get(key, 0.0)
        penalty = self.config.kl_regularization * prior
        delta = self.config.learning_rate * ((self.config.advantage_scale * clipped_advantage) - penalty)
        delta = max(-self.config.clip_range, min(self.config.clip_range, delta))
        updated = round(prior + delta, 4)
        self.preference_table[key] = updated
        self.visit_counts[key] = self.visit_counts.get(key, 0) + 1
        self.state_action_scores.setdefault(state_key, {})[action] = updated
        return updated

    def fit(self, policy_targets: list[dict[str, float | str]]) -> dict[str, object]:
        applied_updates: list[dict[str, object]] = []
        for target in policy_targets:
            state_key = str(target["state_key"])
            action = str(target["action"])
            advantage = float(target["combined_advantage"])
            updated = self.update(state_key, action, advantage)
            applied_updates.append(
                {
                    "state_key": state_key,
                    "action": action,
                    "advantage": round(advantage, 4),
                    "updated_score": updated,
                }
            )
        return {
            "num_updates": len(applied_updates),
            "num_unique_state_actions": len(self.preference_table),
            "applied_updates": applied_updates[:50],
        }

    def top_actions(self, limit: int = 10) -> list[dict[str, object]]:
        ranked = sorted(self.preference_table.items(), key=lambda item: item[1], reverse=True)[:limit]
        return [{"state_action_key": key, "score": score} for key, score in ranked]

    def greedy_action(self, state_key: str) -> str | None:
        actions = self.state_action_scores.get(state_key, {})
        if not actions:
            return None
        return max(actions.items(), key=lambda item: item[1])[0]

    def summary(self) -> dict[str, object]:
        if not self.preference_table:
            return {"num_state_actions": 0, "average_score": 0.0}
        values = list(self.preference_table.values())
        return {
            "num_state_actions": len(self.preference_table),
            "average_score": round(sum(values) / len(values), 4),
            "max_score": round(max(values), 4),
            "min_score": round(min(values), 4),
        }


@dataclass(slots=True)
class MultiHeadPolicyConfig(PolicyUpdateConfig):
    table_weight: float = 1.0
    neural_weight: float = 1.0


class MultiHeadPreferencePolicy:
    def __init__(self, config: MultiHeadPolicyConfig | None = None) -> None:
        self.config = config or MultiHeadPolicyConfig()
        self.preference_tables: dict[str, dict[str, float]] = {head: {} for head in HEAD_NAMES}
        self.state_candidate_scores: dict[str, dict[str, dict[str, float]]] = {head: {} for head in HEAD_NAMES}
        self.visit_counts: dict[str, dict[str, int]] = {head: {} for head in HEAD_NAMES}

    def update(self, head: str, state_key: str, candidate: str, advantage: float) -> float:
        clipped_advantage = max(self.config.min_advantage, min(self.config.max_advantage, advantage))
        key = f"{state_key}::{candidate}"
        table = self.preference_tables[head]
        visits = self.visit_counts[head]
        prior = table.get(key, 0.0)
        penalty = self.config.kl_regularization * prior
        delta = self.config.learning_rate * ((self.config.advantage_scale * clipped_advantage) - penalty)
        delta = max(-self.config.clip_range, min(self.config.clip_range, delta))
        updated = round(prior + delta, 4)
        table[key] = updated
        visits[key] = visits.get(key, 0) + 1
        self.state_candidate_scores[head].setdefault(state_key, {})[candidate] = updated
        return updated

    def fit(self, policy_targets: list[dict[str, float | str | list[str]]]) -> dict[str, object]:
        applied_updates: list[dict[str, object]] = []
        for target in policy_targets:
            head = str(target["head"])
            state_key = str(target["state_key"])
            candidate = str(target["candidate"])
            advantage = float(target["combined_advantage"])
            updated = self.update(head, state_key, candidate, advantage)
            applied_updates.append(
                {
                    "head": head,
                    "state_key": state_key,
                    "candidate": candidate,
                    "advantage": round(advantage, 4),
                    "updated_score": updated,
                }
            )
        return {
            "num_updates": len(applied_updates),
            "num_unique_state_candidates": sum(len(table) for table in self.preference_tables.values()),
            "applied_updates": applied_updates[:100],
            "head_summaries": self.summary()["heads"],
        }

    def score(self, head: str, state_key: str, candidate: str) -> float:
        key = f"{state_key}::{candidate}"
        return float(self.preference_tables.get(head, {}).get(key, 0.0))

    def greedy_candidate(self, head: str, state_key: str, candidates: list[str]) -> str | None:
        scores = {candidate: self.score(head, state_key, candidate) for candidate in candidates}
        if not scores:
            return None
        if all(score == 0.0 for score in scores.values()):
            return None
        return max(scores.items(), key=lambda item: item[1])[0]

    def summary(self) -> dict[str, object]:
        head_summaries: dict[str, dict[str, float]] = {}
        for head in HEAD_NAMES:
            table = self.preference_tables[head]
            if not table:
                head_summaries[head] = {"num_state_candidates": 0, "average_score": 0.0}
                continue
            values = list(table.values())
            head_summaries[head] = {
                "num_state_candidates": len(table),
                "average_score": round(sum(values) / len(values), 4),
                "max_score": round(max(values), 4),
                "min_score": round(min(values), 4),
            }
        total = sum(summary["num_state_candidates"] for summary in head_summaries.values())
        return {"num_state_candidates": total, "heads": head_summaries}

    def to_payload(self) -> dict[str, object]:
        return {
            "config": {
                "learning_rate": self.config.learning_rate,
                "advantage_scale": self.config.advantage_scale,
                "kl_regularization": self.config.kl_regularization,
                "clip_range": self.config.clip_range,
                "min_advantage": self.config.min_advantage,
                "max_advantage": self.config.max_advantage,
                "table_weight": self.config.table_weight,
                "neural_weight": self.config.neural_weight,
            },
            "summary": self.summary(),
            "preference_tables": self.preference_tables,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> "MultiHeadPreferencePolicy":
        config = MultiHeadPolicyConfig(**dict(payload.get("config", {})))
        instance = cls(config=config)
        tables = payload.get("preference_tables", {})
        if isinstance(tables, dict):
            for head in HEAD_NAMES:
                head_table = tables.get(head, {})
                if isinstance(head_table, dict):
                    instance.preference_tables[head] = {str(key): float(value) for key, value in head_table.items()}
                    for full_key, score in instance.preference_tables[head].items():
                        if "::" not in full_key:
                            continue
                        state_key, candidate = full_key.rsplit("::", 1)
                        instance.state_candidate_scores[head].setdefault(state_key, {})[candidate] = score
        return instance

    @classmethod
    def load(cls, path: str | Path) -> "MultiHeadPreferencePolicy":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_payload(payload)
