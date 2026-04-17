from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hr_agent_rl.core.schema import HEAD_NAMES

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, Dataset
except Exception:  # pragma: no cover - optional dependency
    torch = None
    nn = None
    F = None
    DataLoader = None
    Dataset = object

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception:  # pragma: no cover - optional dependency
    AutoModelForCausalLM = None
    AutoTokenizer = None

try:
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
except Exception:  # pragma: no cover - optional dependency
    LoraConfig = None
    PeftModel = None
    TaskType = None
    get_peft_model = None


def transformers_available() -> bool:
    return (
        torch is not None
        and nn is not None
        and F is not None
        and AutoTokenizer is not None
        and AutoModelForCausalLM is not None
    )


def peft_available() -> bool:
    return LoraConfig is not None and TaskType is not None and get_peft_model is not None and PeftModel is not None


def build_structured_target(step: dict[str, Any]) -> tuple[str, dict[str, tuple[int, int]]]:
    parts: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    mapping = {
        "plan": ("plan", step["stages"]["plan"]),
        "action": ("action", step["stages"]["action"]),
        "verify": ("verify", step["stages"]["verify"]),
        "reflect": ("reflection", step["stages"]["reflection"]),
    }
    cursor = 0
    for head in HEAD_NAMES:
        tag, value = mapping[head]
        prefix = f"<{tag}>"
        suffix = f"</{tag}>"
        segment = f"{prefix}{value}{suffix}"
        start = cursor + len(prefix)
        end = start + len(value)
        spans[head] = (start, end)
        parts.append(segment)
        cursor += len(segment)
        if head != HEAD_NAMES[-1]:
            parts.append("\n")
            cursor += 1
    return "".join(parts), spans


def build_structured_generation_samples(rollout: dict[str, object]) -> list[dict[str, object]]:
    samples: list[dict[str, object]] = []
    for trajectory in rollout.get("trajectories", []):
        for step in trajectory.get("steps", []):
            target, spans = build_structured_target(step)
            head_advantages = step.get("head_advantages", {})
            combined_map = {head: float(head_advantages.get(head, {}).get("combined", 0.0)) for head in HEAD_NAMES}
            prompt = (
                "You are a hierarchical agent.\n"
                f"Observation:\n{step['observation']['text']}\n"
                f"Available actions: {step['observation']['available_actions']}\n"
                "Respond using exactly four XML tags: "
                "<plan>...</plan><action>...</action><verify>...</verify><reflection>...</reflection>."
            )
            samples.append(
                {
                    "prompt": prompt,
                    "target": target,
                    "spans": spans,
                    "head_advantages": combined_map,
                    "sequence_advantage": round(sum(combined_map.values()) / max(1, len(HEAD_NAMES)), 4),
                    "task_id": step["observation"]["task_id"],
                    "step_index": int(step["index"]),
                }
            )
    return samples


@dataclass(slots=True)
class HFTrainerConfig:
    model_name: str
    reference_model_name: str = ""
    learning_rate: float = 0.0001
    epochs: int = 1
    batch_size: int = 2
    max_length: int = 256
    base_token_weight: float = 0.02
    ppo_clip_range: float = 0.2
    kl_coefficient: float = 0.02
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.001
    grad_clip_norm: float = 1.0
    bc_coefficient: float = 0.05
    use_lora: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: str = ""
    gradient_accumulation_steps: int = 1
    mixed_precision: str = "no"
    resume_from_checkpoint: str = ""


if transformers_available():

    class StructuredPPODataset(Dataset):
        def __init__(self, samples: list[dict[str, object]]) -> None:
            self.samples = samples

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, index: int) -> dict[str, object]:
            return self.samples[index]


    class CausalLMWithValueHead(nn.Module):
        def __init__(self, model_name: str, config: HFTrainerConfig) -> None:
            super().__init__()
            self.model_name = model_name
            self.config_bundle = config
            self.backbone = AutoModelForCausalLM.from_pretrained(model_name)
            self.lora_enabled = False
            if config.use_lora:
                if not peft_available():
                    raise RuntimeError("PEFT is not available. Install peft to enable LoRA.")
                target_modules = self._resolve_lora_targets(config.lora_target_modules)
                lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=config.lora_r,
                    lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout,
                    target_modules=target_modules,
                )
                self.backbone = get_peft_model(self.backbone, lora_config)
                self.lora_enabled = True
            hidden_size = self._hidden_size(self.backbone)
            self.value_head = nn.Linear(hidden_size, 1)

        @staticmethod
        def _hidden_size(model) -> int:
            config = getattr(model, "config", None)
            if config is None and hasattr(model, "base_model") and hasattr(model.base_model, "config"):
                config = model.base_model.config
            for attr in ("hidden_size", "n_embd", "d_model"):
                value = getattr(config, attr, None)
                if isinstance(value, int) and value > 0:
                    return value
            raise ValueError("Unable to infer hidden size from model config.")

        def _resolve_lora_targets(self, configured: str) -> list[str]:
            if configured.strip():
                return [part.strip() for part in configured.split(",") if part.strip()]
            model_type = str(getattr(self.backbone.config, "model_type", "")).lower()
            if "gpt2" in model_type:
                return ["c_attn", "c_proj"]
            if "llama" in model_type or "mistral" in model_type:
                return ["q_proj", "k_proj", "v_proj", "o_proj"]
            return ["c_attn", "c_proj"]

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            hidden_states = outputs.hidden_states[-1]
            hidden_states_for_value = hidden_states.to(self.value_head.weight.dtype)
            values = self.value_head(hidden_states_for_value).squeeze(-1)
            return {"logits": outputs.logits, "values": values}

        def save_pretrained(self, checkpoint_dir: Path) -> None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.backbone.save_pretrained(checkpoint_dir)
            torch.save(self.value_head.state_dict(), checkpoint_dir / "value_head.pt")

        def load_checkpoint(self, checkpoint_dir: Path, device: torch.device) -> None:
            if not checkpoint_dir.exists():
                return
            if self.lora_enabled and peft_available():
                base_model = AutoModelForCausalLM.from_pretrained(self.model_name)
                self.backbone = PeftModel.from_pretrained(base_model, checkpoint_dir)
                self.backbone.to(device)
            elif (checkpoint_dir / "config.json").exists():
                self.backbone = AutoModelForCausalLM.from_pretrained(checkpoint_dir)
                self.backbone.to(device)
            value_head_path = checkpoint_dir / "value_head.pt"
            if value_head_path.exists():
                self.value_head.load_state_dict(torch.load(value_head_path, map_location=device))

        def trainable_parameter_count(self) -> int:
            return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

        def total_parameter_count(self) -> int:
            return sum(parameter.numel() for parameter in self.parameters())


    class HFStructuredTrainer:
        def __init__(self, config: HFTrainerConfig) -> None:
            self.config = config

        def train(self, rollout: dict[str, object], checkpoint_dir: Path) -> dict[str, object]:
            samples = build_structured_generation_samples(rollout)
            if not samples:
                return {"status": "skipped", "num_samples": 0, "checkpoint_dir": str(checkpoint_dir)}
            try:
                tokenizer = AutoTokenizer.from_pretrained(self.config.model_name, use_fast=True)
                policy_model = CausalLMWithValueHead(self.config.model_name, self.config)
                reference_name = self.config.reference_model_name or self.config.model_name
                reference_model = AutoModelForCausalLM.from_pretrained(reference_name)
            except Exception as exc:
                return {
                    "status": "load_failed",
                    "num_samples": len(samples),
                    "checkpoint_dir": str(checkpoint_dir),
                    "error": str(exc),
                }
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            policy_model.to(device)
            reference_model.to(device)
            reference_model.eval()
            for parameter in reference_model.parameters():
                parameter.requires_grad_(False)
            dataset = StructuredPPODataset(samples)
            loader = DataLoader(
                dataset,
                batch_size=self.config.batch_size,
                shuffle=True,
                collate_fn=lambda batch: self._collate(batch, tokenizer),
            )
            optimizer = torch.optim.AdamW(policy_model.parameters(), lr=self.config.learning_rate)
            scaler = self._make_grad_scaler(device)
            start_epoch = 0
            resumed_from = ""
            if self.config.resume_from_checkpoint:
                resumed_from = self.config.resume_from_checkpoint
                start_epoch = self._resume_checkpoint(policy_model, optimizer, scaler, Path(self.config.resume_from_checkpoint), device)

            total_loss_curve: list[float] = []
            ppo_loss_curve: list[float] = []
            value_loss_curve: list[float] = []
            kl_loss_curve: list[float] = []
            entropy_curve: list[float] = []
            bc_loss_curve: list[float] = []
            head_loss_curves: dict[str, list[float]] = {head: [] for head in HEAD_NAMES}
            effective_mixed_precision = self._effective_mixed_precision(device)
            accumulation_steps = self.config.gradient_accumulation_steps

            policy_model.train()
            for epoch_index in range(start_epoch, self.config.epochs):
                old_policy = deepcopy(policy_model)
                old_policy.to(device)
                old_policy.eval()
                for parameter in old_policy.parameters():
                    parameter.requires_grad_(False)
                epoch_totals = {
                    "total": 0.0,
                    "ppo": 0.0,
                    "value": 0.0,
                    "kl": 0.0,
                    "entropy": 0.0,
                    "bc": 0.0,
                }
                head_totals = {head: 0.0 for head in HEAD_NAMES}
                batches = 0
                optimizer.zero_grad()
                for batch_index, batch in enumerate(loader):
                    batch = self._move_batch_to_device(batch, device)
                    with torch.no_grad():
                        old = old_policy(batch["input_ids"], batch["attention_mask"])
                        ref = reference_model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            use_cache=False,
                        )
                    with self._autocast_context(device):
                        current = policy_model(batch["input_ids"], batch["attention_mask"])
                        losses = self._compute_losses(
                            current=current,
                            old=old,
                            ref_logits=ref.logits,
                            batch=batch,
                        )
                    scaled_loss = losses["total_loss"] / accumulation_steps
                    if scaler is not None:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    should_step = ((batch_index + 1) % accumulation_steps == 0) or ((batch_index + 1) == len(loader))
                    if should_step:
                        if scaler is not None:
                            scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), self.config.grad_clip_norm)
                        if scaler is not None:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()
                        optimizer.zero_grad()

                    epoch_totals["total"] += float(losses["total_loss"].item())
                    epoch_totals["ppo"] += float(losses["ppo_loss"].item())
                    epoch_totals["value"] += float(losses["value_loss"].item())
                    epoch_totals["kl"] += float(losses["kl_loss"].item())
                    epoch_totals["entropy"] += float(losses["entropy_bonus"].item())
                    epoch_totals["bc"] += float(losses["bc_loss"].item())
                    for head in HEAD_NAMES:
                        head_totals[head] += float(losses["head_policy_losses"][head].item())
                    batches += 1

                denom = max(1, batches)
                total_loss_curve.append(round(epoch_totals["total"] / denom, 4))
                ppo_loss_curve.append(round(epoch_totals["ppo"] / denom, 4))
                value_loss_curve.append(round(epoch_totals["value"] / denom, 4))
                kl_loss_curve.append(round(epoch_totals["kl"] / denom, 4))
                entropy_curve.append(round(epoch_totals["entropy"] / denom, 4))
                bc_loss_curve.append(round(epoch_totals["bc"] / denom, 4))
                for head in HEAD_NAMES:
                    head_loss_curves[head].append(round(head_totals[head] / denom, 4))
                self._save_training_state(
                    checkpoint_dir=checkpoint_dir,
                    policy_model=policy_model,
                    optimizer=optimizer,
                    scaler=scaler,
                    tokenizer=tokenizer,
                    completed_epoch=epoch_index + 1,
                    effective_mixed_precision=effective_mixed_precision,
                )

            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            policy_model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            return {
                "status": "trained",
                "num_samples": len(samples),
                "checkpoint_dir": str(checkpoint_dir),
                "model_name": self.config.model_name,
                "reference_model_name": self.config.reference_model_name or self.config.model_name,
                "training_type": "token_level_ppo",
                "lora_enabled": policy_model.lora_enabled,
                "trainable_parameters": policy_model.trainable_parameter_count(),
                "total_parameters": policy_model.total_parameter_count(),
                "gradient_accumulation_steps": accumulation_steps,
                "effective_batch_size": self.config.batch_size * accumulation_steps,
                "mixed_precision": effective_mixed_precision,
                "start_epoch": start_epoch,
                "resumed_from_checkpoint": bool(resumed_from),
                "resume_checkpoint_path": resumed_from,
                "training_state_path": str(checkpoint_dir / "training_state.pt"),
                "loss_curve": total_loss_curve,
                "ppo_loss_curve": ppo_loss_curve,
                "value_loss_curve": value_loss_curve,
                "kl_loss_curve": kl_loss_curve,
                "entropy_curve": entropy_curve,
                "bc_loss_curve": bc_loss_curve,
                "head_loss_curves": head_loss_curves,
                "samples_by_head": self._count_samples_by_head(samples),
            }

        def _compute_losses(
            self,
            current: dict[str, torch.Tensor],
            old: dict[str, torch.Tensor],
            ref_logits: torch.Tensor,
            batch: dict[str, Any],
        ) -> dict[str, torch.Tensor]:
            current_token_logprobs, entropy = self._token_statistics(current["logits"], batch["labels"])
            old_token_logprobs, _ = self._token_statistics(old["logits"], batch["labels"])
            ref_token_logprobs, _ = self._token_statistics(ref_logits, batch["labels"])

            shift_values = current["values"][:, :-1]
            token_advantages = batch["token_advantages"][:, 1:]
            token_returns = batch["token_returns"][:, 1:]
            ppo_weights = batch["ppo_weights"][:, 1:]
            bc_weights = batch["bc_weights"][:, 1:]
            active_mask = (batch["labels"][:, 1:] != -100).float()

            ratio = torch.exp(current_token_logprobs - old_token_logprobs)
            clipped_ratio = torch.clamp(
                ratio,
                1.0 - self.config.ppo_clip_range,
                1.0 + self.config.ppo_clip_range,
            )
            surrogate_one = ratio * token_advantages
            surrogate_two = clipped_ratio * token_advantages
            surrogate = torch.minimum(surrogate_one, surrogate_two)
            ppo_loss = -self._weighted_mean(surrogate, ppo_weights, active_mask)

            value_loss = self._weighted_mean((shift_values - token_returns) ** 2, ppo_weights, active_mask)
            kl_terms = current_token_logprobs - ref_token_logprobs
            kl_loss = self._weighted_mean(kl_terms, ppo_weights, active_mask)
            entropy_bonus = self._weighted_mean(entropy, ppo_weights, active_mask)
            bc_loss = self._weighted_mean(-current_token_logprobs, bc_weights, active_mask)

            head_policy_losses: dict[str, torch.Tensor] = {}
            for head in HEAD_NAMES:
                head_weights = batch["head_weights"][head][:, 1:]
                head_advantages = batch["head_advantages"][head][:, 1:]
                head_surrogate = torch.minimum(ratio * head_advantages, clipped_ratio * head_advantages)
                head_policy_losses[head] = -self._weighted_mean(head_surrogate, head_weights, active_mask)

            total_loss = (
                ppo_loss
                + (self.config.value_coefficient * value_loss)
                + (self.config.kl_coefficient * kl_loss)
                - (self.config.entropy_coefficient * entropy_bonus)
                + (self.config.bc_coefficient * bc_loss)
            )
            return {
                "total_loss": total_loss,
                "ppo_loss": ppo_loss,
                "value_loss": value_loss,
                "kl_loss": kl_loss,
                "entropy_bonus": entropy_bonus,
                "bc_loss": bc_loss,
                "head_policy_losses": head_policy_losses,
            }

        def _token_statistics(
            self,
            logits: torch.Tensor,
            labels: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            shifted_logits = logits[:, :-1, :]
            shifted_labels = labels[:, 1:]
            active_mask = shifted_labels != -100
            safe_labels = shifted_labels.masked_fill(~active_mask, 0)
            log_probs = F.log_softmax(shifted_logits, dim=-1)
            token_logprobs = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
            token_logprobs = token_logprobs * active_mask
            probs = torch.softmax(shifted_logits, dim=-1)
            entropy = -(probs * log_probs).sum(dim=-1) * active_mask
            return token_logprobs, entropy

        @staticmethod
        def _weighted_mean(values: torch.Tensor, weights: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
            effective = weights * active_mask
            numerator = (values * effective).sum()
            denominator = torch.clamp(effective.sum(), min=1.0)
            return numerator / denominator

        @staticmethod
        def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
            moved: dict[str, Any] = {}
            for key, value in batch.items():
                if isinstance(value, dict):
                    moved[key] = {inner_key: inner_value.to(device) for inner_key, inner_value in value.items()}
                else:
                    moved[key] = value.to(device)
            return moved

        def _effective_mixed_precision(self, device: torch.device) -> str:
            requested = self.config.mixed_precision
            if requested == "no":
                return "no"
            if device.type == "cuda":
                if requested == "auto":
                    return "fp16"
                return requested
            if device.type == "cpu":
                if requested in {"bf16", "auto"}:
                    return "bf16"
                return "no"
            return "no"

        def _autocast_context(self, device: torch.device):
            mode = self._effective_mixed_precision(device)
            if mode == "no":
                return nullcontext()
            dtype = torch.float16 if mode == "fp16" else torch.bfloat16
            return torch.autocast(device_type=device.type, dtype=dtype)

        def _make_grad_scaler(self, device: torch.device):
            mode = self._effective_mixed_precision(device)
            if device.type == "cuda" and mode == "fp16":
                return torch.cuda.amp.GradScaler()
            return None

        def _resume_checkpoint(
            self,
            policy_model: CausalLMWithValueHead,
            optimizer,
            scaler,
            checkpoint_dir: Path,
            device: torch.device,
        ) -> int:
            if not checkpoint_dir.exists():
                return 0
            training_state_path = checkpoint_dir / "training_state.pt"
            policy_model.load_checkpoint(checkpoint_dir, device)
            if training_state_path.exists():
                state = torch.load(training_state_path, map_location=device)
                optimizer_state = state.get("optimizer_state")
                if optimizer_state:
                    optimizer.load_state_dict(optimizer_state)
                scaler_state = state.get("scaler_state")
                if scaler is not None and scaler_state:
                    scaler.load_state_dict(scaler_state)
                return int(state.get("completed_epoch", 0))
            return 0

        def _save_training_state(
            self,
            checkpoint_dir: Path,
            policy_model: CausalLMWithValueHead,
            optimizer,
            scaler,
            tokenizer,
            completed_epoch: int,
            effective_mixed_precision: str,
        ) -> None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            policy_model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            torch.save(
                {
                    "completed_epoch": completed_epoch,
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict() if scaler is not None else None,
                    "mixed_precision": effective_mixed_precision,
                    "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
                    "lora_enabled": policy_model.lora_enabled,
                },
                checkpoint_dir / "training_state.pt",
            )

        @staticmethod
        def _count_samples_by_head(samples: list[dict[str, object]]) -> dict[str, int]:
            counts = {head: 0 for head in HEAD_NAMES}
            for sample in samples:
                for head, value in sample["head_advantages"].items():
                    if abs(float(value)) > 1e-6:
                        counts[head] += 1
            return counts

        def _collate(self, batch: list[dict[str, object]], tokenizer) -> dict[str, torch.Tensor]:
            items = [self._encode_sample(sample, tokenizer) for sample in batch]
            max_len = max(len(item["input_ids"]) for item in items)
            pad_id = int(tokenizer.pad_token_id)
            padded: dict[str, list[Any]] = {
                "input_ids": [],
                "attention_mask": [],
                "labels": [],
                "ppo_weights": [],
                "bc_weights": [],
                "token_advantages": [],
                "token_returns": [],
            }
            head_weights = {head: [] for head in HEAD_NAMES}
            head_advantages = {head: [] for head in HEAD_NAMES}

            for item in items:
                pad = max_len - len(item["input_ids"])
                padded["input_ids"].append(item["input_ids"] + ([pad_id] * pad))
                padded["attention_mask"].append(item["attention_mask"] + ([0] * pad))
                padded["labels"].append(item["labels"] + ([-100] * pad))
                padded["ppo_weights"].append(item["ppo_weights"] + ([0.0] * pad))
                padded["bc_weights"].append(item["bc_weights"] + ([0.0] * pad))
                padded["token_advantages"].append(item["token_advantages"] + ([0.0] * pad))
                padded["token_returns"].append(item["token_returns"] + ([0.0] * pad))
                for head in HEAD_NAMES:
                    head_weights[head].append(item["head_weights"][head] + ([0.0] * pad))
                    head_advantages[head].append(item["head_advantages"][head] + ([0.0] * pad))

            return {
                "input_ids": torch.tensor(padded["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(padded["attention_mask"], dtype=torch.long),
                "labels": torch.tensor(padded["labels"], dtype=torch.long),
                "ppo_weights": torch.tensor(padded["ppo_weights"], dtype=torch.float32),
                "bc_weights": torch.tensor(padded["bc_weights"], dtype=torch.float32),
                "token_advantages": torch.tensor(padded["token_advantages"], dtype=torch.float32),
                "token_returns": torch.tensor(padded["token_returns"], dtype=torch.float32),
                "head_weights": {head: torch.tensor(values, dtype=torch.float32) for head, values in head_weights.items()},
                "head_advantages": {
                    head: torch.tensor(values, dtype=torch.float32) for head, values in head_advantages.items()
                },
            }

        def _encode_sample(self, sample: dict[str, object], tokenizer) -> dict[str, Any]:
            prompt_encoding = tokenizer(
                str(sample["prompt"]),
                add_special_tokens=False,
                truncation=True,
                max_length=max(48, self.config.max_length // 2),
            )
            remaining = max(48, self.config.max_length - len(prompt_encoding["input_ids"]))
            target_encoding = tokenizer(
                str(sample["target"]),
                add_special_tokens=False,
                truncation=True,
                max_length=remaining,
                return_offsets_mapping=True,
            )
            prompt_ids = list(prompt_encoding["input_ids"])
            target_ids = list(target_encoding["input_ids"])
            offsets = list(target_encoding["offset_mapping"])
            token_advantages = [0.0] * len(target_ids)
            token_returns = [0.0] * len(target_ids)
            ppo_weights = [0.0] * len(target_ids)
            bc_weights = [self.config.base_token_weight] * len(target_ids)
            head_weights = {head: [0.0] * len(target_ids) for head in HEAD_NAMES}
            head_advantages = {head: [0.0] * len(target_ids) for head in HEAD_NAMES}

            for index, (start, end) in enumerate(offsets):
                if start == end:
                    continue
                for head in HEAD_NAMES:
                    span_start, span_end = sample["spans"][head]
                    if start < span_end and end > span_start:
                        advantage = float(sample["head_advantages"][head])
                        weight = max(self.config.base_token_weight, abs(advantage))
                        head_weights[head][index] = weight
                        head_advantages[head][index] = advantage
                        token_advantages[index] += advantage
                        token_returns[index] += advantage
                        ppo_weights[index] = max(ppo_weights[index], weight)

            input_ids = prompt_ids + target_ids
            attention_mask = [1] * len(input_ids)
            labels = ([-100] * len(prompt_ids)) + target_ids
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "ppo_weights": ([0.0] * len(prompt_ids)) + ppo_weights,
                "bc_weights": ([0.0] * len(prompt_ids)) + bc_weights,
                "token_advantages": ([0.0] * len(prompt_ids)) + token_advantages,
                "token_returns": ([0.0] * len(prompt_ids)) + token_returns,
                "head_weights": {
                    head: ([0.0] * len(prompt_ids)) + values for head, values in head_weights.items()
                },
                "head_advantages": {
                    head: ([0.0] * len(prompt_ids)) + values for head, values in head_advantages.items()
                },
            }

else:

    class HFStructuredTrainer:
        def __init__(self, config: HFTrainerConfig) -> None:
            raise RuntimeError(
                "transformers or torch is not available. Install hr-agent-rl[train] to enable HF PPO training."
            )
