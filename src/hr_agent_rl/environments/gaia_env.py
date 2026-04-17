from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List
import json

from hr_agent_rl.core.schema import StepObservation
from hr_agent_rl.environments.base import StepResult


@dataclass(slots=True)
class GaiaTask:
    task_id: str
    question: str
    answer: str
    tool_context: Dict[str, Dict[str, str]]
    required_tool_calls: int = 1
    required_tool_types: List[str] = field(default_factory=list)
    tool_sequence: List[str] = field(default_factory=list)


class GaiaEnvironment:
    name = "gaia"

    def __init__(self, task: Dict[str, Any]):
        self.task = GaiaTask(**task)
        self.completed = False
        self.evidence: List[str] = []
        self.tool_trace: List[str] = []

    def reset(self) -> StepObservation:
        self.completed = False
        self.evidence = []
        self.tool_trace = []
        return self._build_observation("Task started.")

    def available_actions(self) -> List[str]:
        actions: List[str] = []
        used = set(self.tool_trace)
        for tool_name, payloads in self.task.tool_context.items():
            for key in payloads.keys():
                if tool_name == "search":
                    action = f'tool:search:{{"query": "{key}"}}'
                elif tool_name == "calculator":
                    action = f'tool:calculator:{{"expression": "{key}"}}'
                else:
                    action = f'tool:{tool_name}:{{"query": "{key}"}}'
                if action not in used:
                    actions.append(action)
        actions.append(f"answer[{self.task.answer}]")
        return actions

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "task_id": self.task.task_id,
            "question": self.task.question,
            "tool_types": sorted(self.task.tool_context.keys()),
            "required_tool_calls": self.task.required_tool_calls,
            "sequence_length": len(self.task.tool_sequence),
        }

    def step(self, action: str) -> StepResult:
        action_valid = True
        won = False
        reward = 0.0
        status = "progress"

        if action.startswith("tool:"):
            try:
                _, tool_name, raw_payload = action.split(":", 2)
                payload = json.loads(raw_payload)
            except Exception:
                action_valid = False
                tool_name = "invalid"
                payload = {}

            if action_valid and tool_name in self.task.tool_context:
                expected_action = self._next_expected_action()
                key = next(iter(payload.values()), "")
                result = self.task.tool_context[tool_name].get(key, "No useful result.")
                self.evidence.append(result)
                self.tool_trace.append(action)
                status = f"Tool {tool_name} returned: {result}"
                reward = 0.2 if result != "No useful result." else -0.1
                if expected_action == action:
                    reward += 0.15
                elif self.task.tool_sequence:
                    reward -= 0.1
            else:
                action_valid = False
                status = "Invalid tool call."
                reward = -0.3
        elif action.startswith("answer["):
            answer = action[len("answer["):-1]
            self.completed = True
            sequence_complete = self._sequence_complete()
            types_complete = self._required_tool_types_satisfied()
            enough_calls = len(self.tool_trace) >= self.task.required_tool_calls
            won = (
                answer.strip().lower() == self.task.answer.lower()
                and enough_calls
                and types_complete
                and sequence_complete
            )
            status = "Answer submitted."
            reward = 1.0 if won else -0.6
        else:
            action_valid = False
            status = "Unknown action."
            reward = -0.3

        observation = self._build_observation(status)
        return StepResult(
            observation=observation,
            reward=reward,
            done=self.completed,
            info={
                "won": won,
                "action_valid": action_valid,
                "evidence": list(self.evidence),
                "target_answer": self.task.answer,
                "tool_trace": list(self.tool_trace),
            },
        )

    def _required_tool_types_satisfied(self) -> bool:
        if not self.task.required_tool_types:
            return True
        used_types = {action.split(":", 2)[1] for action in self.tool_trace if action.startswith("tool:")}
        return set(self.task.required_tool_types).issubset(used_types)

    def _next_expected_action(self) -> str | None:
        sequence = self.task.tool_sequence
        if not sequence:
            return None
        trace_index = len(self.tool_trace)
        if trace_index >= len(sequence):
            return None
        return sequence[trace_index]

    def _sequence_complete(self) -> bool:
        if not self.task.tool_sequence:
            return True
        return self.tool_trace[: len(self.task.tool_sequence)] == self.task.tool_sequence

    def _build_observation(self, status: str) -> StepObservation:
        next_expected = self._next_expected_action()
        answer_ready = (
            len(self.tool_trace) >= self.task.required_tool_calls
            and self._required_tool_types_satisfied()
            and (next_expected is None)
        )
        text = (
            f"Question: {self.task.question}\n"
            f"Status: {status}\n"
            f"Evidence: {self.evidence}\n"
            f"Tool Trace: {self.tool_trace}\n"
            f"Required Tool Calls: {self.task.required_tool_calls}\n"
            f"Next Expected Tool: {next_expected}\n"
            f"Answer Ready: {answer_ready}\n"
        )
        return StepObservation(
            task_id=self.task.task_id,
            text=text,
            available_actions=self.available_actions(),
            metadata={
                "answer": self.task.answer,
                "tool_context": self.task.tool_context,
                "tool_candidates": self.available_actions(),
                "required_tool_calls": self.task.required_tool_calls,
                "required_tool_types": list(self.task.required_tool_types),
                "tool_sequence": list(self.task.tool_sequence),
                "next_tool_candidates": [next_expected] if next_expected else [],
                "answer_ready": answer_ready,
            },
        )
