from hr_agent_rl.environments.factory import build_environment_bundle
from hr_agent_rl.rewards.schedule import RewardSchedule


def test_environment_bundle_uses_split_files():
    bundle = build_environment_bundle("webshop", "data/webshop")
    assert bundle.sizes() == {"train": 360, "val": 60, "test": 300}


def test_reward_schedule_warms_up():
    schedule = RewardSchedule(warmup_steps=4)
    assert schedule.scale(1) < 1.0
    assert schedule.scale(4) == 1.0
