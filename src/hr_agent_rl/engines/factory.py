from __future__ import annotations

from hr_agent_rl.engines.base import EngineConfig
from hr_agent_rl.engines.mock_engine import MockInferenceEngine
from hr_agent_rl.engines.policy_server import PolicyServerClient, PolicyServerConfig


def available_engines() -> list[str]:
    return ["mock", "policy_server"]


def build_engine(name: str = "mock", **kwargs):
    if name == "mock":
        return MockInferenceEngine(EngineConfig(name=name, **kwargs))
    if name == "policy_server":
        return PolicyServerClient(PolicyServerConfig(**kwargs))
    raise ValueError(f"Unsupported engine: {name}")


def engine_defaults(name: str) -> dict[str, object]:
    if name == "mock":
        return EngineConfig(name="mock").to_dict()
    if name == "policy_server":
        return PolicyServerConfig().to_dict()
    raise ValueError(f"Unsupported engine: {name}")


def build_default_engine():
    return build_engine("mock")


def engine_registry() -> dict[str, dict[str, object]]:
    return {name: engine_defaults(name) for name in available_engines()}
