from __future__ import annotations

from hr_agent_rl.core.schema import StepObservation
from hr_agent_rl.environments.prompts import GAIA_PROMPT, WEBSHOP_PROMPT


def format_available_actions(observation: StepObservation) -> str:
    return "\n".join(f"- {action}" for action in observation.available_actions)


def observation_header(observation: StepObservation) -> str:
    return f"task_id={observation.task_id} candidates={len(observation.available_actions)}"


def adapt_webshop_observation(observation: StepObservation) -> str:
    return WEBSHOP_PROMPT.format(
        task=observation.metadata.get("target_item", observation.task_id),
        observation=f"{observation_header(observation)}\n{observation.text}",
        actions=format_available_actions(observation),
    )


def adapt_gaia_observation(observation: StepObservation) -> str:
    return GAIA_PROMPT.format(
        task=observation.metadata.get("answer", observation.task_id),
        observation=f"{observation_header(observation)}\n{observation.text}",
        actions=format_available_actions(observation),
    )


def adapt_observation(environment: str, observation: StepObservation) -> str:
    if environment == "webshop":
        return adapt_webshop_observation(observation)
    if environment == "gaia":
        return adapt_gaia_observation(observation)
    raise ValueError(f"Unsupported environment: {environment}")
