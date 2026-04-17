from __future__ import annotations

from hr_agent_rl.core.schema import HeadRewardBreakdown, RewardBreakdown, StageOutput, VerifierDecision


def compute_head_rewards(
    stages: StageOutput,
    reward: RewardBreakdown,
    decision: VerifierDecision,
    feedback: dict[str, object],
    environment_reward: float,
    recovery_used: bool,
) -> HeadRewardBreakdown:
    action_valid = bool(feedback.get("action_valid", True))
    won = bool(feedback.get("won", False))
    done = bool(won or stages.action.startswith("answer["))
    bad_outcome = (not action_valid) or environment_reward < 0 or (done and not won)
    high_risk_prediction = decision.trigger_search or decision.should_retry

    plan_reward = (
        reward.plan_alignment_reward
        + 0.5 * reward.action_validity_reward
        + 0.35 * reward.outcome_reward
        - 0.2 * reward.efficiency_penalty
    )
    if stages.plan == "Inspect the state, choose the highest value action, then verify the next state.":
        plan_reward -= 0.1

    action_reward = (
        environment_reward
        + reward.action_validity_reward
        + reward.tool_selection_reward
        - reward.efficiency_penalty
    )
    if won:
        action_reward += 0.2

    verify_reward = 0.0
    if high_risk_prediction and bad_outcome:
        verify_reward += 0.9
    elif (not high_risk_prediction) and (not bad_outcome):
        verify_reward += 0.5
    elif high_risk_prediction and not bad_outcome:
        verify_reward -= 0.25
    else:
        verify_reward -= 0.8
    if recovery_used:
        verify_reward += 0.25
    if decision.trigger_search and environment_reward >= 0:
        verify_reward += 0.15

    reflection_reward = reward.reflection_recovery_reward
    if recovery_used:
        reflection_reward += 0.7
    elif "retry" in stages.reflection.lower() and bad_outcome:
        reflection_reward += 0.15
    elif bad_outcome:
        reflection_reward -= 0.35
    if not action_valid and "avoid repeating" in stages.reflection.lower():
        reflection_reward += 0.1

    return HeadRewardBreakdown(
        plan=round(plan_reward, 4),
        action=round(action_reward, 4),
        verify=round(verify_reward, 4),
        reflect=round(reflection_reward, 4),
    )
