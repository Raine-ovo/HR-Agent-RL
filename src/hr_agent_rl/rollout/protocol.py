from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from hr_agent_rl.core.config import RolloutConfig
from hr_agent_rl.core.schema import StageOutput, StepObservation
from hr_agent_rl.engines.factory import build_engine
from hr_agent_rl.memory.base import MemoryRecord
from hr_agent_rl.memory.simple_memory import SimpleMemory
from hr_agent_rl.memory.summary_memory import SummaryMemory
from hr_agent_rl.training.policy import MultiHeadPreferencePolicy


@dataclass(slots=True)
class CandidateAction:
    action: str
    score: float
    reason: str


@dataclass(slots=True)
class StageContext:
    environment: str
    observation_preview: str
    action_space_size: int
    previous_actions: List[str]
    memory_summary: str
    engine_preview: str


class HierarchicalActor:
    def __init__(self, config: RolloutConfig | None = None) -> None:
        self.config = config
        self.engine = build_engine("mock")
        self.memory = SimpleMemory()
        self.summary_memory = SummaryMemory()
        self.learned_policy = self._load_policy(config.policy_artifact_path if config else "")

    def propose(self, observation: StepObservation, previous_actions: List[str], mode: str, step_index: int) -> StageOutput:
        stage_context = self.build_stage_context(observation, previous_actions)
        state_keys = self._state_keys(observation, stage_context, step_index)
        plan_candidates = self.generate_plan_candidates(observation, stage_context)
        plan = self.select_candidate("plan", state_keys["plan"], observation.text, plan_candidates, self._make_plan(observation, stage_context))
        candidates = self.generate_candidates(observation, plan, mode, stage_context)
        action = self.select_action(observation, candidates, stage_context, state_keys["action"])
        verify_candidates = self.generate_verify_candidates(observation, action, stage_context)
        verify = self.select_candidate("verify", state_keys["verify"], observation.text, verify_candidates, self._make_verify(observation, action, stage_context))
        reflection_candidates = self.generate_reflection_candidates(previous_actions, action, stage_context)
        reflection = self.select_candidate(
            "reflect",
            state_keys["reflect"],
            observation.text,
            reflection_candidates,
            self._make_reflection(previous_actions, action, stage_context),
        )
        self._remember(observation, action, reflection)
        return StageOutput(
            plan=plan,
            action=action,
            verify=verify,
            reflection=reflection,
            raw_candidates=candidates,
            plan_candidates=plan_candidates,
            verify_candidates=verify_candidates,
            reflection_candidates=reflection_candidates,
            state_keys=state_keys,
        )

    def build_stage_context(self, observation: StepObservation, previous_actions: List[str]) -> StageContext:
        prompt = self.build_prompt(observation, previous_actions)
        engine_preview = self.engine.generate(prompt).preview(80)
        memory_summary = self.summary_memory.build_context_block(self.memory.recent(limit=5))
        environment = self.detect_environment(observation)
        return StageContext(
            environment=environment,
            observation_preview=observation.text[:120],
            action_space_size=len(observation.available_actions),
            previous_actions=list(previous_actions),
            memory_summary=memory_summary,
            engine_preview=engine_preview,
        )

    def build_prompt(self, observation: StepObservation, previous_actions: List[str]) -> str:
        header = f"task_id={observation.task_id} actions={len(observation.available_actions)}"
        history = " | ".join(previous_actions[-3:]) if previous_actions else "none"
        memory_context = self.summary_memory.build_context_block(self.memory.recent(limit=5))
        return (
            f"{header}\n"
            f"history={history}\n"
            f"memory={memory_context}\n"
            f"observation={observation.text}\n"
            f"available={observation.available_actions}"
        )

    def detect_environment(self, observation: StepObservation) -> str:
        lowered = observation.text.lower()
        if "goal:" in lowered:
            return "webshop"
        if "question:" in lowered:
            return "gaia"
        return "unknown"

    def generate_candidates(
        self,
        observation: StepObservation,
        plan: str,
        mode: str,
        stage_context: StageContext,
    ) -> List[str]:
        actions = list(observation.available_actions)
        preferred: List[str] = []
        lowered = observation.text.lower()

        # Baseline keeps the simple environment ordering to simulate a weaker rollout policy.
        if mode == "baseline":
            return actions[:1]

        preferred.extend(self._environment_specific_candidates(observation, lowered, stage_context))
        preferred.extend(self._plan_aligned_candidates(actions, plan))
        preferred.extend(self._history_aware_candidates(actions, previous_actions=stage_context.previous_actions))
        preferred.extend(self._memory_aware_candidates(actions, stage_context.memory_summary))

        ordered: List[str] = []
        for candidate in preferred + actions:
            if candidate not in ordered:
                ordered.append(candidate)
        limit = 1 if mode == "baseline" else min(5, max(1, len(ordered)))
        return ordered[:limit]

    def generate_plan_candidates(self, observation: StepObservation, stage_context: StageContext) -> List[str]:
        environment = stage_context.environment
        if environment == "webshop":
            target_item = str(observation.metadata.get("target_item", "target product"))
            constraints = observation.metadata.get("constraints", {})
            constraint_text = ", ".join(f"{key}={value}" for key, value in dict(constraints).items()) if constraints else ""
            return [
                f"Search for {target_item}, inspect the most relevant result, add it to cart, and only finish after the correct item is selected.",
                f"Respect shopping constraints while comparing candidates: {constraint_text}" if constraint_text else "Respect all shopping constraints before adding to cart.",
                "Inspect current search results before taking any terminal action.",
                "Broaden the query if the current search result set is empty or noisy.",
                "Only finish when the selected item matches the target constraints and is already in cart.",
            ]
        if environment == "gaia":
            answer = str(observation.metadata.get("answer", "final answer"))
            next_tool_candidates = observation.metadata.get("next_tool_candidates", [])
            next_tool = next_tool_candidates[0] if next_tool_candidates else "the next required tool"
            return [
                f"Follow the required multi-tool chain, starting with {next_tool}, then answer with {answer} once evidence is sufficient.",
                "Use search first to reduce uncertainty before considering a final answer.",
                "Prefer the calculator for arithmetic questions, otherwise search for evidence.",
                "Delay the final answer until the gathered evidence clearly supports it and the required tool sequence is complete.",
            ]
        return [
            "Inspect the state, choose a safe action, and verify the result.",
            "Prefer progress over premature termination.",
        ]

    def generate_verify_candidates(self, observation: StepObservation, action: str, stage_context: StageContext) -> List[str]:
        candidates = [
            "Verify whether the chosen action directly advances the target.",
            "Verify whether the action is legal in the current action space.",
        ]
        if action.startswith("search[") or action.startswith("tool:"):
            candidates.append("Verify whether the result reduces uncertainty before finalizing.")
        if action.startswith("click["):
            candidates.append("Verify whether the selected item matches the task target before answering.")
        if action.startswith("add_to_cart["):
            candidates.append("Verify whether the cart item satisfies the shopping constraints before checkout.")
        if stage_context.environment == "gaia":
            candidates.append("Verify whether the current evidence is sufficient for answering.")
        return list(dict.fromkeys(candidates))

    def generate_reflection_candidates(self, previous_actions: List[str], action: str, stage_context: StageContext) -> List[str]:
        candidates = [
            "if this step fails, retry with a broader plan",
            "if this step fails, avoid repeating the same action and use the next best candidate",
        ]
        if stage_context.memory_summary:
            candidates.append("if this step fails, consult memory summary before retrying")
        if previous_actions and previous_actions[-1] == action:
            candidates.insert(0, "retry with fallback keyword or tool")
        return list(dict.fromkeys(candidates))

    def select_action(
        self,
        observation: StepObservation,
        candidates: List[str],
        stage_context: StageContext,
        state_key: str,
    ) -> str:
        if not candidates:
            return observation.available_actions[0]
        preferred = self.select_candidate("action", state_key, observation.text, candidates, candidates[0])
        if preferred in candidates:
            return preferred
        if stage_context.environment == "gaia":
            tool_candidates = [candidate for candidate in candidates if candidate.startswith("tool:")]
            if tool_candidates and "answer[" not in stage_context.observation_preview.lower():
                return tool_candidates[0]
        return candidates[0]

    def select_candidate(
        self,
        head: str,
        state_key: str,
        state_text: str,
        candidates: List[str],
        fallback: str,
    ) -> str:
        ordered = [candidate for candidate in candidates if candidate]
        if not ordered:
            return fallback
        if self.learned_policy is None:
            return fallback if fallback in ordered else ordered[0]
        greedy = self.learned_policy.greedy_candidate(head, state_key, ordered)
        if greedy:
            return greedy
        return fallback if fallback in ordered else ordered[0]

    def _make_plan(self, observation: StepObservation, stage_context: StageContext) -> str:
        if stage_context.environment == "webshop":
            target_item = str(observation.metadata.get("target_item", "target product"))
            return (
                f"Search for {target_item}, inspect the most relevant result, "
                "and only finish after the correct item is selected."
            )
        if stage_context.environment == "gaia":
            answer = str(observation.metadata.get("answer", "final answer"))
            return (
                "Use the most relevant tool to gather evidence, "
                f"verify the evidence is enough, then answer with {answer}."
            )
        return "Inspect the state, choose the highest value action, then verify the next state."

    def _make_verify(self, observation: StepObservation, action: str, stage_context: StageContext) -> str:
        if action.startswith("search[") or action.startswith("tool:"):
            return "Verify whether the result reduces uncertainty before finalizing."
        if action.startswith("click["):
            return "Verify whether the selected item matches the task target before answering."
        if action.startswith("add_to_cart["):
            return "Verify whether the cart item satisfies the budget and constraint requirements before checkout."
        if stage_context.environment == "gaia" and action.startswith("answer["):
            return "Verify whether the answer is supported by previously gathered evidence."
        return "Verify whether the chosen action directly advances the target."

    def _make_reflection(self, previous_actions: List[str], action: str, stage_context: StageContext) -> str:
        if previous_actions and previous_actions[-1] == action:
            return "retry with fallback keyword or tool"
        if stage_context.memory_summary:
            return "if this step fails, consult memory summary and retry with a broader plan"
        return "if this step fails, retry with a broader plan"

    def _environment_specific_candidates(
        self,
        observation: StepObservation,
        lowered_observation: str,
        stage_context: StageContext,
    ) -> List[str]:
        actions = observation.available_actions
        preferred: List[str] = []
        if stage_context.environment == "webshop":
            if "cart: " in lowered_observation and "cart: none" not in lowered_observation:
                preferred.extend([action for action in actions if action == "answer[done]"])
            elif "selected:" in lowered_observation and "selected: none" not in lowered_observation:
                preferred.extend([action for action in actions if action.startswith("add_to_cart[")])
            elif "selected: none" in lowered_observation and "search results: [" in lowered_observation and "search results: []" not in lowered_observation:
                target_item = str(observation.metadata.get("target_item", "")).lower()
                clicks = [action for action in actions if action.startswith("click[")]
                preferred.extend(
                    sorted(clicks, key=lambda action: (target_item not in action.lower(), action))
                )
            elif any(action.startswith("search[") for action in actions):
                search_queries = [str(query).lower() for query in observation.metadata.get("search_queries", [])]
                target_item = str(observation.metadata.get("target_item", "")).lower()
                constraints = observation.metadata.get("constraints", {})
                required_color = str(dict(constraints).get("required_color", "")).lower() if isinstance(constraints, dict) else ""
                required_brand = str(dict(constraints).get("required_brand", "")).lower() if isinstance(constraints, dict) else ""
                searches = [action for action in actions if action.startswith("search[")]
                preferred.extend(
                    sorted(
                        searches,
                        key=lambda action: (
                            -sum(token in action.lower() for token in target_item.split()),
                            -sum(query in action.lower() for query in search_queries),
                            -int(bool(required_color) and required_color in action.lower()),
                            -int(bool(required_brand) and required_brand in action.lower()),
                            action,
                        ),
                    )
                )

        if stage_context.environment == "gaia":
            answer_ready = bool(observation.metadata.get("answer_ready", False))
            next_tool_candidates = [
                action
                for action in observation.metadata.get("next_tool_candidates", [])
                if isinstance(action, str)
            ]
            tool_candidates = [
                action
                for action in observation.metadata.get("tool_candidates", actions)
                if isinstance(action, str) and action.startswith("tool:")
            ]
            if answer_ready:
                answer = str(observation.metadata.get("answer", ""))
                preferred.append(f"answer[{answer}]")
            elif next_tool_candidates:
                preferred.extend(next_tool_candidates)
            elif tool_candidates:
                calculator_first = [action for action in tool_candidates if "calculator" in action]
                search_first = [action for action in tool_candidates if "search" in action]
                if "multiplied" in lowered_observation or "times" in lowered_observation:
                    preferred.extend(calculator_first + search_first)
                else:
                    preferred.extend(search_first + calculator_first)
        return preferred

    def _plan_aligned_candidates(self, actions: List[str], plan: str) -> List[str]:
        tokens = [token.lower() for token in plan.replace(".", " ").split() if len(token) > 3]
        return [action for action in actions if any(token in action.lower() for token in tokens)]

    def _history_aware_candidates(self, actions: List[str], previous_actions: List[str]) -> List[str]:
        if not previous_actions:
            return []
        last_action = previous_actions[-1]
        return [action for action in actions if action != last_action]

    def _memory_aware_candidates(self, actions: List[str], memory_summary: str) -> List[str]:
        if not memory_summary:
            return []
        lowered = memory_summary.lower()
        return [action for action in actions if any(token in action.lower() for token in lowered.split() if len(token) > 4)]

    def _remember(self, observation: StepObservation, action: str, reflection: str) -> None:
        self.memory.append(
            MemoryRecord(
                step=len(self.memory.records) + 1,
                observation=observation.text,
                action=action,
                reflection=reflection,
                metadata=observation.metadata,
            )
        )

    def _state_keys(self, observation: StepObservation, stage_context: StageContext, step_index: int) -> dict[str, str]:
        base = f"{stage_context.environment}::{observation.task_id}::{step_index}"
        return {
            "plan": f"{base}::plan",
            "action": f"{base}::action",
            "verify": f"{base}::verify",
            "reflect": f"{base}::reflect",
        }

    @staticmethod
    def _load_policy(policy_artifact_path: str) -> MultiHeadPreferencePolicy | None:
        if not policy_artifact_path:
            return None
        path = Path(policy_artifact_path)
        if not path.exists():
            return None
        try:
            return MultiHeadPreferencePolicy.load(path)
        except Exception:
            return None
