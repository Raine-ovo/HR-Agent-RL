from hr_agent_rl.core.config import load_rollout_config
from hr_agent_rl.rollout.collector import HierarchicalRolloutEngine
from hr_agent_rl.training.policy import AdvantageWeightedPolicy
from hr_agent_rl.training.trainer import PolicyTrainer


def test_gigpo_plus_emits_policy_targets():
    rollout = HierarchicalRolloutEngine(load_rollout_config("configs/smoke_webshop.json")).run()
    estimator_output = rollout["advantages"]
    assert "policy_targets" in estimator_output
    assert estimator_output["policy_targets"]
    assert "advantage_summary" in estimator_output


def test_advantage_weighted_policy_updates_table():
    policy = AdvantageWeightedPolicy()
    fit_result = policy.fit(
        [
            {
                "state_key": "webshop::task::1",
                "task_id": "task",
                "environment": "webshop",
                "step_index": 1.0,
                "action": "search[item]",
                "combined_advantage": 1.2,
                "success": "true",
            }
        ]
    )
    assert fit_result["num_updates"] == 1
    assert policy.summary()["num_state_actions"] == 1


def test_policy_trainer_outputs_objective_breakdown():
    result = PolicyTrainer(load_rollout_config("configs/smoke_webshop.json")).train()
    assert "policy_update" in result
    assert "objective_breakdown" in result
    assert "top_policy_actions" in result
