DEFAULT_GAMMA = 0.99
DEFAULT_MAX_STEPS = 8
SUPPORTED_ENVIRONMENTS = ("webshop", "gaia")
SUPPORTED_MODES = ("baseline", "full")
SUPPORTED_TRAINING_BACKENDS = ("table", "torch", "hybrid")
DEFAULT_BEAM_SIZE = 3
DEFAULT_SEARCH_BUDGET = 2
DEFAULT_RETRY_BUDGET = 1

REWARD_WEIGHT_KEYS = (
    "outcome_reward",
    "action_validity_reward",
    "tool_selection_reward",
    "plan_alignment_reward",
    "efficiency_penalty",
    "reflection_recovery_reward",
)


def default_reward_weights() -> dict[str, float]:
    return {
        "outcome_reward": 1.0,
        "action_validity_reward": 0.5,
        "tool_selection_reward": 0.2,
        "plan_alignment_reward": 0.4,
        "efficiency_penalty": 0.1,
        "reflection_recovery_reward": 0.3,
    }


def supported_config_summary() -> dict[str, object]:
    return {
        "environments": list(SUPPORTED_ENVIRONMENTS),
        "modes": list(SUPPORTED_MODES),
        "reward_keys": list(REWARD_WEIGHT_KEYS),
    }
