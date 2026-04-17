from __future__ import annotations


def compare_runs(baseline: dict[str, float], improved: dict[str, float]) -> dict[str, float]:
    return {
        "success_rate_gain": round(improved["success_rate"] - baseline["success_rate"], 4),
        "reward_gain": round(improved["average_reward"] - baseline["average_reward"], 4),
        "step_delta": round(improved["average_steps"] - baseline["average_steps"], 4),
    }


def summarize_training_result(result: dict[str, object]) -> dict[str, object]:
    return {
        "learned_actions": len(result.get("learned_action_preferences", {})),
        "buffer_size": result.get("buffer_size", 0),
        "successful_trajectories": result.get("successful_trajectories", 0),
        "failed_trajectories": result.get("failed_trajectories", 0),
    }


def training_health(result: dict[str, object]) -> str:
    successful = int(result.get("successful_trajectories", 0))
    failed = int(result.get("failed_trajectories", 0))
    if successful > failed:
        return "healthy"
    if successful == failed:
        return "mixed"
    return "needs_improvement"


def training_report(result: dict[str, object]) -> dict[str, object]:
    return {
        "summary": summarize_training_result(result),
        "health": training_health(result),
        "top_actions": result.get("top_actions", [])[:5],
    }
