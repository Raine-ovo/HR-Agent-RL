from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import hashlib

from hr_agent_rl.core.schema import HEAD_NAMES

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
except Exception:  # pragma: no cover - optional dependency
    torch = None
    nn = None
    Dataset = object
    DataLoader = None


def torch_available() -> bool:
    return torch is not None


def _hash_features(text: str, width: int) -> list[float]:
    vector = [0.0] * width
    tokens = [token for token in text.lower().replace("\n", " ").split() if token]
    if not tokens:
        return vector
    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        index = int(digest, 16) % width
        vector[index] += 1.0
    scale = float(len(tokens))
    return [value / scale for value in vector]


def build_pairwise_samples(rollout: dict[str, object]) -> list[dict[str, object]]:
    samples: list[dict[str, object]] = []
    for trajectory in rollout.get("trajectories", []):
        for step in trajectory.get("steps", []):
            observation = step["observation"]["text"]
            stages = step["stages"]
            head_advantages = step.get("head_advantages", {})
            state_keys = stages.get("state_keys", {})
            candidate_map = {
                "plan": (stages.get("plan"), stages.get("plan_candidates", [])),
                "action": (stages.get("action"), stages.get("raw_candidates", [])),
                "verify": (stages.get("verify"), stages.get("verify_candidates", [])),
                "reflect": (stages.get("reflection"), stages.get("reflection_candidates", [])),
            }
            for head in HEAD_NAMES:
                chosen, candidates = candidate_map[head]
                candidates = [candidate for candidate in candidates if isinstance(candidate, str) and candidate]
                negatives = [candidate for candidate in candidates if candidate != chosen]
                if not chosen or not negatives:
                    continue
                combined = float(head_advantages.get(head, {}).get("combined", 0.0))
                episode_advantage = float(head_advantages.get(head, {}).get("episode", 0.0))
                step_advantage = float(head_advantages.get(head, {}).get("step", 0.0))
                local_reward = float(head_advantages.get(head, {}).get("local", 0.0))
                weight = max(0.2, abs(combined))
                if combined >= 0:
                    for negative in negatives:
                        samples.append(
                            {
                                "head": head,
                                "state_text": observation,
                                "state_key": state_keys.get(head, ""),
                                "positive": chosen,
                                "negative": negative,
                                "weight": weight,
                                "value_target": combined,
                                "episode_target": episode_advantage,
                                "step_target": step_advantage,
                                "local_target": local_reward,
                            }
                        )
                else:
                    for negative in negatives:
                        samples.append(
                            {
                                "head": head,
                                "state_text": observation,
                                "state_key": state_keys.get(head, ""),
                                "positive": negative,
                                "negative": chosen,
                                "weight": weight,
                                "value_target": combined,
                                "episode_target": episode_advantage,
                                "step_target": step_advantage,
                                "local_target": local_reward,
                            }
                        )
    return samples


@dataclass(slots=True)
class TorchTrainerConfig:
    hidden_size: int = 64
    learning_rate: float = 0.005
    epochs: int = 6
    batch_size: int = 16
    feature_width: int = 128
    value_loss_weight: float = 0.25
    regularization_weight: float = 0.02
    consistency_weight: float = 0.05


if torch_available():

    class PairwisePreferenceDataset(Dataset):
        def __init__(self, samples: list[dict[str, object]], feature_width: int) -> None:
            self.samples = samples
            self.feature_width = feature_width

        def __len__(self) -> int:
            return len(self.samples)

        def _encode(self, head: str, state_text: str, candidate: str) -> list[float]:
            return _hash_features(state_text, self.feature_width) + _hash_features(candidate, self.feature_width)

        def __getitem__(self, index: int) -> dict[str, object]:
            sample = self.samples[index]
            head = str(sample["head"])
            return {
                "state": torch.tensor(_hash_features(str(sample["state_text"]), self.feature_width), dtype=torch.float32),
                "positive": torch.tensor(_hash_features(str(sample["positive"]), self.feature_width), dtype=torch.float32),
                "negative": torch.tensor(_hash_features(str(sample["negative"]), self.feature_width), dtype=torch.float32),
                "head_index": torch.tensor(HEAD_NAMES.index(head), dtype=torch.long),
                "weight": torch.tensor(float(sample["weight"]), dtype=torch.float32),
                "value_target": torch.tensor(float(sample["value_target"]), dtype=torch.float32),
                "episode_target": torch.tensor(float(sample["episode_target"]), dtype=torch.float32),
                "step_target": torch.tensor(float(sample["step_target"]), dtype=torch.float32),
                "local_target": torch.tensor(float(sample["local_target"]), dtype=torch.float32),
            }


    class SharedMultiHeadNetwork(nn.Module):
        def __init__(self, feature_width: int, hidden_size: int) -> None:
            super().__init__()
            self.state_encoder = nn.Sequential(
                nn.Linear(feature_width, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
            )
            self.candidate_encoder = nn.Sequential(
                nn.Linear(feature_width, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
            )
            self.head_embedding = nn.Embedding(len(HEAD_NAMES), hidden_size)
            self.scorers = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(hidden_size * 3, hidden_size),
                        nn.ReLU(),
                        nn.Linear(hidden_size, 1),
                    )
                    for _ in HEAD_NAMES
                ]
            )
            self.value_heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(hidden_size, hidden_size // 2),
                        nn.ReLU(),
                        nn.Linear(hidden_size // 2, 1),
                    )
                    for _ in HEAD_NAMES
                ]
            )

        def _combine(
            self,
            state_features: torch.Tensor,
            candidate_features: torch.Tensor,
            head_index: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            state_repr = self.state_encoder(state_features)
            candidate_repr = self.candidate_encoder(candidate_features)
            head_repr = self.head_embedding(head_index)
            combined = torch.cat([state_repr, candidate_repr, head_repr], dim=-1)
            return combined, state_repr

        def score(
            self,
            state_features: torch.Tensor,
            candidate_features: torch.Tensor,
            head_index: torch.Tensor,
        ) -> torch.Tensor:
            combined, _ = self._combine(state_features, candidate_features, head_index)
            outputs = []
            for idx, scorer in enumerate(self.scorers):
                mask = head_index == idx
                if mask.any():
                    outputs.append((mask, scorer(combined[mask]).squeeze(-1)))
            scores = torch.zeros(state_features.size(0), device=state_features.device)
            for mask, values in outputs:
                scores[mask] = values
            return scores

        def value(self, state_features: torch.Tensor, head_index: torch.Tensor) -> torch.Tensor:
            state_repr = self.state_encoder(state_features)
            outputs = []
            for idx, value_head in enumerate(self.value_heads):
                mask = head_index == idx
                if mask.any():
                    outputs.append((mask, value_head(state_repr[mask]).squeeze(-1)))
            values = torch.zeros(state_features.size(0), device=state_features.device)
            for mask, preds in outputs:
                values[mask] = preds
            return values


    class TorchMultiHeadTrainer:
        def __init__(self, config: TorchTrainerConfig | None = None) -> None:
            self.config = config or TorchTrainerConfig()
            self.model = SharedMultiHeadNetwork(
                feature_width=self.config.feature_width,
                hidden_size=self.config.hidden_size,
            )

        def train(self, rollout: dict[str, object], checkpoint_path: Path) -> dict[str, object]:
            samples = build_pairwise_samples(rollout)
            if not samples:
                return {"status": "skipped", "num_samples": 0, "checkpoint_path": str(checkpoint_path)}
            dataset = PairwisePreferenceDataset(samples, feature_width=self.config.feature_width)
            loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
            losses: list[float] = []
            pairwise_losses: list[float] = []
            value_losses: list[float] = []
            regularization_losses: list[float] = []
            consistency_losses: list[float] = []
            per_head = defaultdict(int)
            for sample in samples:
                per_head[str(sample["head"])] += 1

            for _ in range(self.config.epochs):
                epoch_total = 0.0
                epoch_pairwise = 0.0
                epoch_value = 0.0
                epoch_regularization = 0.0
                epoch_consistency = 0.0
                batches = 0
                for batch in loader:
                    positive_scores = self.model.score(batch["state"], batch["positive"], batch["head_index"])
                    negative_scores = self.model.score(batch["state"], batch["negative"], batch["head_index"])
                    value_predictions = self.model.value(batch["state"], batch["head_index"])
                    margin = positive_scores - negative_scores
                    pairwise_loss = -(torch.log(torch.sigmoid(margin) + 1e-6) * batch["weight"]).mean()
                    value_loss = torch.mean((value_predictions - batch["value_target"]) ** 2)
                    regularization_loss = 0.5 * ((positive_scores ** 2).mean() + (negative_scores ** 2).mean())
                    consistency_target = batch["episode_target"] + batch["step_target"]
                    consistency_loss = torch.mean((value_predictions - consistency_target) ** 2)
                    loss = (
                        pairwise_loss
                        + (self.config.value_loss_weight * value_loss)
                        + (self.config.regularization_weight * regularization_loss)
                        + (self.config.consistency_weight * consistency_loss)
                    )
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    epoch_total += float(loss.item())
                    epoch_pairwise += float(pairwise_loss.item())
                    epoch_value += float(value_loss.item())
                    epoch_regularization += float(regularization_loss.item())
                    epoch_consistency += float(consistency_loss.item())
                    batches += 1
                denom = max(1, batches)
                losses.append(round(epoch_total / denom, 4))
                pairwise_losses.append(round(epoch_pairwise / denom, 4))
                value_losses.append(round(epoch_value / denom, 4))
                regularization_losses.append(round(epoch_regularization / denom, 4))
                consistency_losses.append(round(epoch_consistency / denom, 4))

            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": self.model.state_dict(),
                    "config": {
                        "hidden_size": self.config.hidden_size,
                        "learning_rate": self.config.learning_rate,
                        "epochs": self.config.epochs,
                        "batch_size": self.config.batch_size,
                        "feature_width": self.config.feature_width,
                        "value_loss_weight": self.config.value_loss_weight,
                        "regularization_weight": self.config.regularization_weight,
                        "consistency_weight": self.config.consistency_weight,
                    },
                },
                checkpoint_path,
            )
            return {
                "status": "trained",
                "num_samples": len(samples),
                "loss_curve": losses,
                "pairwise_loss_curve": pairwise_losses,
                "value_loss_curve": value_losses,
                "regularization_loss_curve": regularization_losses,
                "consistency_loss_curve": consistency_losses,
                "checkpoint_path": str(checkpoint_path),
                "samples_by_head": dict(sorted(per_head.items())),
                "model_type": "shared_encoder_multihead_scorer",
            }
else:

    class TorchMultiHeadTrainer:
        def __init__(self, config: TorchTrainerConfig | None = None) -> None:
            raise RuntimeError("PyTorch is not available. Install hr-agent-rl[train] to enable neural training.")
