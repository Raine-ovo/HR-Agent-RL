from __future__ import annotations


def choose_retry_action(available_actions: list[str], failed_action: str) -> str | None:
    for action in available_actions:
        if action != failed_action:
            return action
    return None


def retry_candidates(available_actions: list[str], failed_action: str) -> list[str]:
    return [action for action in available_actions if action != failed_action]


def should_retry(action_valid: bool, retries_left: int) -> bool:
    return (not action_valid) and retries_left > 0


def retry_plan(available_actions: list[str], failed_action: str, retries_left: int) -> dict[str, object]:
    return {
        "should_retry": should_retry(failed_action in available_actions, retries_left),
        "candidates": retry_candidates(available_actions, failed_action),
        "retries_left": retries_left,
    }


def retry_summary(available_actions: list[str], failed_action: str, retries_left: int) -> str:
    plan = retry_plan(available_actions, failed_action, retries_left)
    return (
        f"should_retry={plan['should_retry']} "
        f"candidates={len(plan['candidates'])} "
        f"retries_left={plan['retries_left']}"
    )
