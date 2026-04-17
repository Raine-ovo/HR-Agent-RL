from hr_agent_rl.analysis.compare import environment_winners
from hr_agent_rl.analysis.visualize import compare_bar
from hr_agent_rl.core.constants import supported_config_summary
from hr_agent_rl.core.schema import ExperimentRecord
from hr_agent_rl.training.preference import export_preference_preview
from hr_agent_rl.utils.text import keyword_overlap


def test_supported_config_summary_exposes_environments():
    summary = supported_config_summary()
    assert "webshop" in summary["environments"]


def test_environment_winners_groups_records():
    records = [
        ExperimentRecord("a", "webshop", 0.3, 1.0, 4.0),
        ExperimentRecord("b", "webshop", 0.8, 2.0, 3.0),
        ExperimentRecord("c", "gaia", 0.6, 1.5, 2.0),
    ]
    winners = environment_winners(records)
    assert winners["webshop"] == "b"


def test_export_preference_preview_extracts_actions():
    preview = export_preference_preview(
        [
            {
                "chosen": {"stages": {"action": "search[item]"}},
                "rejected": {"stages": {"action": "answer[done]"}},
            }
        ]
    )
    assert preview[0]["chosen_action"] == "search[item]"


def test_keyword_overlap_counts_shared_tokens():
    assert keyword_overlap("buy ergonomic mouse", "mouse ergonomic setup") >= 2


def test_compare_bar_renders_label():
    rendered = compare_bar("success", 0.5, 1.0)
    assert "success" in rendered
