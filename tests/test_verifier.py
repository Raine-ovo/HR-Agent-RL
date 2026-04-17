from hr_agent_rl.core.schema import StepObservation, StageOutput
from hr_agent_rl.verifiers.rule_based import RuleBasedVerifier


def test_verifier_flags_repeated_invalid_action():
    verifier = RuleBasedVerifier()
    observation = StepObservation(task_id="t1", text="Goal: buy mouse", available_actions=["search[mouse]"], metadata={})
    stages = StageOutput(
        plan="Search mouse.",
        action="click[unknown]",
        verify="uncertain if valid",
        reflection="fallback soon",
    )
    decision = verifier.evaluate(observation, stages, ["click[unknown]"])
    assert decision.trigger_search is True
    assert decision.risk_level in {"medium", "high"}
