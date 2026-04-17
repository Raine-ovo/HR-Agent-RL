from __future__ import annotations


def build_case_summary(trajectory: dict[str, object]) -> dict[str, object]:
    steps = trajectory.get("steps", [])
    return {
        "task_id": trajectory.get("task_id"),
        "success": trajectory.get("success"),
        "num_steps": len(steps),
        "final_action": steps[-1]["stages"]["action"] if steps else None,
    }


def extract_failure_cases(trajectories: list[dict[str, object]]) -> list[dict[str, object]]:
    return [build_case_summary(item) for item in trajectories if not item.get("success", False)]


def extract_success_cases(trajectories: list[dict[str, object]]) -> list[dict[str, object]]:
    return [build_case_summary(item) for item in trajectories if item.get("success", False)]


def render_casebook(trajectories: list[dict[str, object]]) -> str:
    lines = ["# Casebook", ""]
    for summary in [build_case_summary(item) for item in trajectories]:
        lines.append(
            f"- task_id={summary['task_id']} success={summary['success']} "
            f"steps={summary['num_steps']} final_action={summary['final_action']}"
        )
    return "\n".join(lines)


def casebook_stats(trajectories: list[dict[str, object]]) -> dict[str, int]:
    return {
        "num_cases": len(trajectories),
        "num_success": len(extract_success_cases(trajectories)),
        "num_failure": len(extract_failure_cases(trajectories)),
    }
