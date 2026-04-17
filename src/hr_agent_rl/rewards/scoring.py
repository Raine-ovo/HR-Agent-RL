from __future__ import annotations


def compute_alignment(plan: str, action: str) -> float:
    if not plan or not action:
        return -0.5
    keywords = [token for token in plan.replace(".", " ").split() if len(token) > 3]
    return 1.0 if any(token.lower() in action.lower() for token in keywords) else -0.5


def compute_efficiency_penalty(step_index: int, weight: float) -> float:
    return max(0.0, step_index - 1) * weight


def compute_tool_bonus(action: str, action_valid: bool) -> float:
    if not action.startswith("tool:"):
        return 0.0
    return 1.0 if action_valid else -1.0


def compute_recovery_reward(recovery_used: bool, reflection: str) -> float:
    return 1.0 if recovery_used and "retry" in reflection.lower() else 0.0


def score_components(
    plan: str,
    action: str,
    action_valid: bool,
    step_index: int,
    efficiency_weight: float,
    recovery_used: bool,
    reflection: str,
) -> dict[str, float]:
    return {
        "alignment": compute_alignment(plan, action),
        "tool_bonus": compute_tool_bonus(action, action_valid),
        "efficiency_penalty": compute_efficiency_penalty(step_index, efficiency_weight),
        "recovery_reward": compute_recovery_reward(recovery_used, reflection),
    }
