from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any
import json

from hr_agent_rl.core.validation import validate_rollout_config


@dataclass(slots=True)
class RolloutConfig:
    name: str
    environment: str
    dataset_path: str
    mode: str
    max_steps: int
    beam_size: int
    search_budget: int
    retry_budget: int
    policy_temperature: float
    reward_weights: Dict[str, float]
    policy_artifact_path: str = ""
    training_backend: str = "hybrid"
    enable_multihead: bool = True
    neural_hidden_size: int = 64
    neural_epochs: int = 6
    neural_learning_rate: float = 0.005
    neural_batch_size: int = 16
    neural_model_name: str = ""
    hf_reference_model_name: str = ""
    hf_learning_rate: float = 0.0001
    hf_epochs: int = 1
    hf_max_length: int = 256
    hf_ppo_clip_range: float = 0.2
    hf_kl_coefficient: float = 0.02
    hf_value_coefficient: float = 0.5
    hf_entropy_coefficient: float = 0.001
    hf_grad_clip_norm: float = 1.0
    hf_bc_coefficient: float = 0.05
    hf_use_lora: bool = False
    hf_lora_r: int = 8
    hf_lora_alpha: int = 16
    hf_lora_dropout: float = 0.05
    hf_lora_target_modules: str = ""
    hf_gradient_accumulation_steps: int = 1
    hf_mixed_precision: str = "no"
    hf_resume_from_checkpoint: str = ""


@dataclass(slots=True)
class ExperimentSuite:
    experiments: list[str]


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_rollout_config(path: str | Path) -> RolloutConfig:
    data = load_json(path)
    validate_rollout_config(data)
    return RolloutConfig(**data)


def load_experiment_suite(path: str | Path) -> ExperimentSuite:
    data = load_json(path)
    return ExperimentSuite(**data)
