from pathlib import Path

from hr_agent_rl.analysis.report import ExperimentReportBuilder
from hr_agent_rl.core.dataset import BenchmarkDataset


def test_dataset_split_stats_exist():
    dataset = BenchmarkDataset("data/webshop")
    stats = dataset.describe()
    assert stats["tasks"] == 720
    assert stats["train"] == 360
    assert stats["val"] == 60
    assert stats["test"] == 300


def test_report_builder_renders_markdown_table():
    payload = {
        "runs": [
            {
                "name": "demo_run",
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
    assert "| Name | Success Rate | Avg Reward | Avg Steps | Invalid Action Rate |" in markdown
    assert "demo_run" in markdown
