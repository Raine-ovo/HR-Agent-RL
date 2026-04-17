from hr_agent_rl.core.config import load_rollout_config
from hr_agent_rl.rollout.collector import HierarchicalRolloutEngine


def test_full_webshop_rollout_runs():
    config = load_rollout_config("configs/smoke_webshop.json")
    result = HierarchicalRolloutEngine(config).run()
    assert "metrics" in result
    assert result["metrics"]["average_steps"] >= 1
    assert len(result["trajectories"]) == 10
