from hr_agent_rl.engines.factory import build_engine
from hr_agent_rl.training.evaluator import compare_runs


def test_mock_engine_builds():
    engine = build_engine("mock")
    response = engine.generate("hello world")
    assert response.tokens >= 1


def test_compare_runs_reports_gains():
    gains = compare_runs(
        {"success_rate": 0.3, "average_reward": 1.0, "average_steps": 4.0},
        {"success_rate": 0.8, "average_reward": 2.5, "average_steps": 3.0},
    )
    assert gains["success_rate_gain"] == 0.5
