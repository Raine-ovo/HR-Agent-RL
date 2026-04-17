from __future__ import annotations


def build_preference_pairs(trajectories: list[dict[str, object]]) -> list[dict[str, object]]:
    pairs: list[dict[str, object]] = []
    for trajectory in trajectories:
        steps = trajectory.get("steps", [])
        if len(steps) >= 2:
            pairs.append({"chosen": steps[0], "rejected": steps[-1]})
    return pairs


def summarize_preference_pairs(pairs: list[dict[str, object]]) -> dict[str, int]:
    return {
        "num_pairs": len(pairs),
        "num_distinct_examples": len({id(pair["chosen"]) for pair in pairs}),
    }


def export_preference_preview(pairs: list[dict[str, object]], limit: int = 5) -> list[dict[str, object]]:
    previews: list[dict[str, object]] = []
    for pair in pairs[:limit]:
        previews.append(
            {
                "chosen_action": pair["chosen"]["stages"]["action"],
                "rejected_action": pair["rejected"]["stages"]["action"],
            }
        )
    return previews


def preference_markdown(pairs: list[dict[str, object]], limit: int = 5) -> str:
    lines = ["| Chosen | Rejected |", "| --- | --- |"]
    for preview in export_preference_preview(pairs, limit=limit):
        lines.append(f"| {preview['chosen_action']} | {preview['rejected_action']} |")
    return "\n".join(lines)
