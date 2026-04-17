from hr_agent_rl.core.schema import StepObservation, StageOutput
from hr_agent_rl.rewards.composer import ProcessRewardComposer


def test_reward_breakdown_contains_total_signal():
    composer = ProcessRewardComposer(
        {
            "outcome_reward": 1.0,
            "action_validity_reward": 0.5,
            "tool_selection_reward": 0.2,
            "plan_alignment_reward": 0.4,
            "efficiency_penalty": 0.1,
            "reflection_recovery_reward": 0.3,
        }
    )
    observation = StepObservation(task_id="t1", text="Goal: buy mouse", available_actions=["search[mouse]"], metadata={})
    stages = StageOutput(
        plan="Search mouse then finish.",
        action="search[mouse]",
        verify="Check results",
        reflection="retry with fallback keyword",
    )
    breakdown = composer.compose(observation, stages, {"action_valid": True, "won": False}, step_index=2, recovery_used=True)
    assert breakdown.total > 0
