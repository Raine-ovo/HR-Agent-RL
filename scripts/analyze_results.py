#!/usr/bin/env python3
from pathlib import Path

from hr_agent_rl.analysis.report import ExperimentReportBuilder


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    json_path = root / "outputs" / "experiments" / "suite_results.json"
    markdown_path = root / "outputs" / "experiments" / "suite_results.md"
    ExperimentReportBuilder().write_markdown(json_path, markdown_path)
    print({"report": str(markdown_path)})


if __name__ == "__main__":
    main()
