from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ModularStageResult:
    plan: str
    action: str
    verify: str
    reflection: str

    def to_tags(self) -> str:
        return (
            f"<plan>{self.plan}</plan>\n"
            f"<action>{self.action}</action>\n"
            f"<verify>{self.verify}</verify>\n"
            f"<reflection>{self.reflection}</reflection>"
        )


class ModularStageProcessor:
    def process(self, plan: str, action: str, verify: str, reflection: str) -> ModularStageResult:
        return ModularStageResult(plan=plan.strip(), action=action.strip(), verify=verify.strip(), reflection=reflection.strip())

    def from_dict(self, payload: dict[str, str]) -> ModularStageResult:
        return self.process(
            plan=payload.get("plan", ""),
            action=payload.get("action", ""),
            verify=payload.get("verify", ""),
            reflection=payload.get("reflection", ""),
        )
