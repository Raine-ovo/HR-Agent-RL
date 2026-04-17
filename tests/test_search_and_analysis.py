from hr_agent_rl.analysis.casebook import render_casebook
from hr_agent_rl.analysis.visualize import metric_bars
from hr_agent_rl.core.schema import StepObservation
from hr_agent_rl.rollout.search import AdaptiveBeamSearcher


def test_searcher_scores_matching_candidate_first():
    observation = StepObservation(
        task_id="ws_001",
        text="Goal: buy mouse",
        available_actions=["search[mouse]", "answer[done]"],
        metadata={"target_item": "ergonomic mouse"},
    )
    ranked = AdaptiveBeamSearcher().select(observation, ["answer[done]", "search[mouse]"], budget=2)
    assert ranked[0].action == "search[mouse]"


def test_metric_bars_returns_multiple_bars():
    bars = metric_bars({"success_rate": 1.0, "invalid_action_rate": 0.2})
    assert len(bars) == 2


def test_casebook_renders_text():
    content = render_casebook([{"task_id": "x", "success": True, "steps": [{"stages": {"action": "answer[done]"}}]}])
    assert "task_id=x" in content
