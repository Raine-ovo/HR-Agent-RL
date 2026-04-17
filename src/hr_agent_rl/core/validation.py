from __future__ import annotations

from hr_agent_rl.core.constants import SUPPORTED_ENVIRONMENTS, SUPPORTED_MODES, SUPPORTED_TRAINING_BACKENDS
from hr_agent_rl.core.exceptions import ConfigValidationError


def require_field(data: dict[str, object], key: str) -> object:
    if key not in data:
        raise ConfigValidationError(f"Missing required config field: {key}")
    return data[key]


def validate_reward_weights(weights: object) -> None:
    if not isinstance(weights, dict):
        raise ConfigValidationError("reward_weights must be a dictionary")
    expected = {
        "outcome_reward",
        "action_validity_reward",
        "tool_selection_reward",
        "plan_alignment_reward",
        "efficiency_penalty",
        "reflection_recovery_reward",
    }
    missing = expected - set(weights.keys())
    if missing:
        raise ConfigValidationError(f"reward_weights missing keys: {sorted(missing)}")


def validate_budget_fields(data: dict[str, object]) -> None:
    if int(data.get("beam_size", 0)) <= 0:
        raise ConfigValidationError("beam_size must be positive")
    if int(data.get("retry_budget", 0)) < 0:
        raise ConfigValidationError("retry_budget must be non-negative")
    if float(data.get("policy_temperature", 0.0)) < 0:
        raise ConfigValidationError("policy_temperature must be non-negative")


def validate_rollout_config(data: dict[str, object]) -> None:
    require_field(data, "name")
    require_field(data, "dataset_path")
    environment = require_field(data, "environment")
    mode = require_field(data, "mode")
    if environment not in SUPPORTED_ENVIRONMENTS:
        raise ConfigValidationError(f"Unsupported environment: {environment}")
    if mode not in SUPPORTED_MODES:
        raise ConfigValidationError(f"Unsupported mode: {mode}")
    if int(data.get("max_steps", 0)) <= 0:
        raise ConfigValidationError("max_steps must be positive")
    if int(data.get("search_budget", 0)) < 0:
        raise ConfigValidationError("search_budget must be non-negative")
    validate_budget_fields(data)
    validate_reward_weights(require_field(data, "reward_weights"))
    backend = str(data.get("training_backend", "hybrid"))
    if backend not in SUPPORTED_TRAINING_BACKENDS:
        raise ConfigValidationError(f"Unsupported training_backend: {backend}")
    if int(data.get("neural_hidden_size", 64)) <= 0:
        raise ConfigValidationError("neural_hidden_size must be positive")
    if int(data.get("neural_epochs", 1)) <= 0:
        raise ConfigValidationError("neural_epochs must be positive")
    if float(data.get("neural_learning_rate", 0.005)) <= 0:
        raise ConfigValidationError("neural_learning_rate must be positive")
    if int(data.get("neural_batch_size", 1)) <= 0:
        raise ConfigValidationError("neural_batch_size must be positive")
    if float(data.get("hf_learning_rate", 0.0001)) <= 0:
        raise ConfigValidationError("hf_learning_rate must be positive")
    if int(data.get("hf_epochs", 1)) <= 0:
        raise ConfigValidationError("hf_epochs must be positive")
    if int(data.get("hf_max_length", 1)) <= 0:
        raise ConfigValidationError("hf_max_length must be positive")
    if float(data.get("hf_ppo_clip_range", 0.2)) <= 0:
        raise ConfigValidationError("hf_ppo_clip_range must be positive")
    if float(data.get("hf_kl_coefficient", 0.02)) < 0:
        raise ConfigValidationError("hf_kl_coefficient must be non-negative")
    if float(data.get("hf_value_coefficient", 0.5)) < 0:
        raise ConfigValidationError("hf_value_coefficient must be non-negative")
    if float(data.get("hf_entropy_coefficient", 0.001)) < 0:
        raise ConfigValidationError("hf_entropy_coefficient must be non-negative")
    if float(data.get("hf_grad_clip_norm", 1.0)) <= 0:
        raise ConfigValidationError("hf_grad_clip_norm must be positive")
    if float(data.get("hf_bc_coefficient", 0.05)) < 0:
        raise ConfigValidationError("hf_bc_coefficient must be non-negative")
    if int(data.get("hf_lora_r", 8)) <= 0:
        raise ConfigValidationError("hf_lora_r must be positive")
    if int(data.get("hf_lora_alpha", 16)) <= 0:
        raise ConfigValidationError("hf_lora_alpha must be positive")
    if float(data.get("hf_lora_dropout", 0.05)) < 0:
        raise ConfigValidationError("hf_lora_dropout must be non-negative")
    if int(data.get("hf_gradient_accumulation_steps", 1)) <= 0:
        raise ConfigValidationError("hf_gradient_accumulation_steps must be positive")
    mixed_precision = str(data.get("hf_mixed_precision", "no"))
    if mixed_precision not in {"no", "fp16", "bf16", "auto"}:
        raise ConfigValidationError("hf_mixed_precision must be one of: no, fp16, bf16, auto")
