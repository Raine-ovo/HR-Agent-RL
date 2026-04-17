from __future__ import annotations

from hr_agent_rl.analysis.report import ExperimentReportBuilder
from hr_agent_rl.core.config import load_experiment_suite, load_rollout_config
from hr_agent_rl.rollout.collector import HierarchicalRolloutEngine
from hr_agent_rl.training.trainer import PolicyTrainer
from hr_agent_rl.utils.io import ensure_output_dir, write_json
from hr_agent_rl.utils.metrics import summarize_runs


def run_rollout_command(config_path: str) -> dict[str, object]:
    config = load_rollout_config(config_path)
    result = HierarchicalRolloutEngine(config).run()
    return result["metrics"]


def run_train_command(config_path: str) -> dict[str, object]:
    config = load_rollout_config(config_path)
    result = PolicyTrainer(config).train()
    return {
        "learned_actions": len(result["learned_action_preferences"]),
        "multihead_targets": result.get("multihead_policy_targets", 0),
        "training_health": result.get("training_health", "unknown"),
        "neural_status": result.get("neural_training", {}).get("status", "unknown"),
        "hf_status": result.get("hf_training", {}).get("status", "unknown"),
    }


def run_experiment_command(config_path: str) -> dict[str, object]:
    suite = load_experiment_suite(config_path)
    summaries = []
    for item in suite.experiments:
        config = load_rollout_config(item)
        result = HierarchicalRolloutEngine(config).run()
        summaries.append({"name": config.name, "metrics": result["metrics"]})
    payload = {"runs": summaries, "summary": summarize_runs(summaries)}
    output_dir = ensure_output_dir("experiments")
    json_path = output_dir / "suite_results.json"
    write_json(json_path, payload)
    ExperimentReportBuilder().write_markdown(json_path, output_dir / "suite_results.md")
    return {"runs": len(summaries), "best_run": payload["summary"]["best_run"]}
