from __future__ import annotations

from pathlib import Path
from typing import Any
import json

from hr_agent_rl.core.schema import ExperimentRecord
from hr_agent_rl.utils.metrics import average_metric, summarize_runs


class ExperimentReportBuilder:
    def _to_records(self, payload: dict[str, Any]) -> list[ExperimentRecord]:
        records: list[ExperimentRecord] = []
        for run in payload.get("runs", []):
            metrics = run["metrics"]
            records.append(
                ExperimentRecord(
                    name=run["name"],
                    environment=run["name"].split("_")[-1],
                    success_rate=metrics["success_rate"],
                    average_reward=metrics["average_reward"],
                    average_steps=metrics["average_steps"],
                )
            )
        return records

    def build_markdown(self, payload: dict[str, Any]) -> str:
        runs = payload.get("runs", [])
        summary = summarize_runs(runs)
        records = self._to_records(payload)
        lines = [
            "# Experiment Report",
            "",
            "## Summary",
            "",
            f"- total runs: {len(runs)}",
            f"- best run: {summary['best_run']}",
            f"- best success rate: {summary['best_success_rate']}",
            f"- average success rate: {summary['average_success_rate']}",
            f"- average reward: {average_metric(runs, 'average_reward')}",
            f"- average steps: {average_metric(runs, 'average_steps')}",
            "",
            "## Runs",
            "",
            "| Name | Success Rate | Avg Reward | Avg Steps | Invalid Action Rate |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for run in runs:
            metrics = run["metrics"]
            lines.append(
                f"| {run['name']} | {metrics['success_rate']} | {metrics['average_reward']} | "
                f"{metrics['average_steps']} | {metrics['invalid_action_rate']} |"
            )
        lines.extend(self._build_record_section(records))
        lines.append("")
        return "\n".join(lines)

    def _build_record_section(self, records: list[ExperimentRecord]) -> list[str]:
        if not records:
            return []
        lines = ["", "## Record View", "", "| Name | Env | Success | Reward | Steps |", "| --- | --- | ---: | ---: | ---: |"]
        for record in records:
            lines.append(
                f"| {record.name} | {record.environment} | {record.success_rate} | "
                f"{record.average_reward} | {record.average_steps} |"
            )
        return lines

    def write_markdown(self, json_path: str | Path, markdown_path: str | Path) -> Path:
        with open(json_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        content = self.build_markdown(payload)
        markdown_path = Path(markdown_path)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(content, encoding="utf-8")
        return markdown_path
