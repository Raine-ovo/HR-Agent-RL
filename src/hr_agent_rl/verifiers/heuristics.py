from __future__ import annotations


def repeated_action_penalty(action: str, previous_actions: list[str]) -> float:
    return 0.3 if previous_actions and previous_actions[-1] == action else 0.0


def out_of_action_space_penalty(action: str, available_actions: list[str]) -> float:
    return 0.5 if action not in available_actions and not action.startswith("tool:") else 0.0


def uncertainty_penalty(verify: str, reflection: str) -> float:
    text = f"{verify} {reflection}".lower()
    return 0.2 if "uncertain" in text or "fallback" in text else 0.0


def aggregate_risk(*penalties: float) -> float:
    return sum(penalties)


def risk_level(score: float) -> str:
    if score >= 0.7:
        return "high"
    if score >= 0.4:
        return "medium"
    return "low"


def risk_report(*penalties: float) -> dict[str, float | str]:
    score = aggregate_risk(*penalties)
    return {"score": round(score, 4), "level": risk_level(score)}
