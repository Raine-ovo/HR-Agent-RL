from __future__ import annotations

from hr_agent_rl.core.schema import Trajectory


def discounted_returns(rewards: list[float], gamma: float = 0.99) -> list[float]:
    running = 0.0
    returns = [0.0 for _ in rewards]
    for index in reversed(range(len(rewards))):
        running = rewards[index] + gamma * running
        returns[index] = round(running, 4)
    return returns


def discounted_returns_from_trajectories(trajectories: list[Trajectory], gamma: float = 0.99) -> dict[str, list[float]]:
    payload: dict[str, list[float]] = {}
    for trajectory in trajectories:
        rewards = [step.reward.total for step in trajectory.steps]
        payload[trajectory.task_id] = discounted_returns(rewards, gamma=gamma)
    return payload


def generalized_advantage_estimation(
    rewards: list[float],
    values: list[float],
    gamma: float = 0.99,
    lam: float = 0.95,
) -> list[float]:
    if not rewards:
        return []
    if len(rewards) != len(values):
        raise ValueError("rewards and values must have the same length")
    advantages = [0.0 for _ in rewards]
    running = 0.0
    for index in reversed(range(len(rewards))):
        next_value = values[index + 1] if index + 1 < len(values) else 0.0
        delta = rewards[index] + gamma * next_value - values[index]
        running = delta + gamma * lam * running
        advantages[index] = round(running, 4)
    return advantages


def bootstrap_returns(
    rewards: list[float],
    last_value: float,
    gamma: float = 0.99,
) -> list[float]:
    running = last_value
    returns = [0.0 for _ in rewards]
    for index in reversed(range(len(rewards))):
        running = rewards[index] + gamma * running
        returns[index] = round(running, 4)
    return returns
