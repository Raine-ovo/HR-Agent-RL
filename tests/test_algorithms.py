from hr_agent_rl.algorithms.advantages import combine_advantages, episode_advantages
from hr_agent_rl.algorithms.grouping import summarize_group_sizes
from hr_agent_rl.algorithms.registry import AlgorithmRegistry
from hr_agent_rl.algorithms.returns import discounted_returns


def test_discounted_returns_runs():
    returns = discounted_returns([1.0, 0.5, -0.5], gamma=0.9)
    assert len(returns) == 3
    assert returns[0] > returns[-1]


def test_episode_advantages_center_values():
    grouped = episode_advantages({"webshop": [1.0, 3.0, 5.0]})
    assert grouped["webshop"][1] == 0.0


def test_algorithm_registry_builds_gigpo_plus():
    estimator = AlgorithmRegistry().build("gigpo_plus")
    assert estimator is not None


def test_group_size_summary_counts_groups():
    summary = summarize_group_sizes({"a": [1.0], "b": [1.0, 2.0], "c": [1.0, 2.0]})
    assert summary[1] == 1
    assert summary[2] == 2


def test_combine_advantages_merges_components():
    combined = combine_advantages({"env": [0.5, -0.5]}, {"step": [0.25, -0.25]})
    assert combined["combined_advantages"][0] == 0.75
