from hr_agent_rl.analysis.report import ExperimentReportBuilder
from hr_agent_rl.environments.splits import split_report
from hr_agent_rl.rewards.models import RewardWeights
from hr_agent_rl.tools.registry import ToolRegistry


def test_tool_registry_groups_categories():
    categories = ToolRegistry().categories()
    assert "retrieval" in categories
    assert "math" in categories


def test_reward_weights_positive_terms():
    weights = RewardWeights(1.0, 0.5, 0.2, 0.4, 0.1, 0.3)
    assert weights.positive_terms() == 2.4


def test_split_report_contains_ratios():
    report = split_report("data/webshop")
    assert "ratios" in report
    assert report["stats"]["tasks"] == 720


def test_report_builder_includes_record_view():
    payload = {
        "runs": [
            {
                "name": "full_webshop",
                "metrics": {
                    "success_rate": 1.0,
                    "average_reward": 2.0,
                    "average_steps": 3.0,
                    "invalid_action_rate": 0.0,
                },
            }
        ]
    }
    markdown = ExperimentReportBuilder().build_markdown(payload)
    assert "## Record View" in markdown
