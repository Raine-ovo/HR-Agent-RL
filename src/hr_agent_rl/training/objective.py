from __future__ import annotations


def clipped_policy_objective(advantage: float, score: float, clip_range: float) -> float:
    clipped_score = max(-clip_range, min(clip_range, score))
    return round(advantage * clipped_score, 4)


def conservative_penalty(score: float, coefficient: float) -> float:
    return round(abs(score) * coefficient, 4)


def update_objective_breakdown(
    policy_targets: list[dict[str, float | str]],
    preference_table: dict[str, float],
    clip_range: float,
    penalty_coefficient: float,
) -> dict[str, object]:
    objectives: list[float] = []
    penalties: list[float] = []
    for target in policy_targets:
        key = f"{target['state_key']}::{target['action']}"
        score = float(preference_table.get(key, 0.0))
        advantage = float(target["combined_advantage"])
        objectives.append(clipped_policy_objective(advantage, score, clip_range))
        penalties.append(conservative_penalty(score, penalty_coefficient))
    if not objectives:
        return {
            "mean_objective": 0.0,
            "mean_penalty": 0.0,
            "net_objective": 0.0,
            "num_updates": 0,
        }
    mean_objective = sum(objectives) / len(objectives)
    mean_penalty = sum(penalties) / len(penalties)
    return {
        "mean_objective": round(mean_objective, 4),
        "mean_penalty": round(mean_penalty, 4),
        "net_objective": round(mean_objective - mean_penalty, 4),
        "num_updates": len(objectives),
    }


def preference_margin_report(preference_pairs: list[dict[str, object]]) -> dict[str, float]:
    if not preference_pairs:
        return {"num_pairs": 0.0, "chosen_first_rate": 0.0}
    chosen_first = 0
    for pair in preference_pairs:
        chosen_action = str(pair["chosen"]["stages"]["action"])
        rejected_action = str(pair["rejected"]["stages"]["action"])
        if chosen_action != rejected_action:
            chosen_first += 1
    return {
        "num_pairs": float(len(preference_pairs)),
        "chosen_first_rate": round(chosen_first / len(preference_pairs), 4),
    }
