import pytest

from hr_agent_rl.core.validation import validate_rollout_config
from hr_agent_rl.utils.text import normalize_text


def test_config_validation_accepts_valid_config():
    validate_rollout_config(
        {
            "name": "test_run",
            "dataset_path": "data/webshop/tasks.json",
            "environment": "webshop",
            "mode": "full",
            "max_steps": 4,
            "beam_size": 2,
            "search_budget": 1,
            "retry_budget": 1,
            "policy_temperature": 0.1,
            "reward_weights": {
                "outcome_reward": 1.0,
                "action_validity_reward": 0.5,
                "tool_selection_reward": 0.2,
                "plan_alignment_reward": 0.4,
                "efficiency_penalty": 0.1,
                "reflection_recovery_reward": 0.3,
            },
        }
    )


def test_config_validation_rejects_invalid_environment():
    with pytest.raises(Exception):
        validate_rollout_config(
            {
                "name": "bad_run",
                "dataset_path": "data/webshop/tasks.json",
                "environment": "unknown",
                "mode": "full",
                "max_steps": 4,
                "beam_size": 2,
                "search_budget": 1,
                "retry_budget": 0,
                "policy_temperature": 0.0,
                "reward_weights": {
                    "outcome_reward": 1.0,
                    "action_validity_reward": 0.5,
                    "tool_selection_reward": 0.2,
                    "plan_alignment_reward": 0.4,
                    "efficiency_penalty": 0.1,
                    "reflection_recovery_reward": 0.3,
                },
            }
        )


def test_normalize_text_compacts_spaces():
    assert normalize_text("  Hello    WORLD ") == "hello world"
