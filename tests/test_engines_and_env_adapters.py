from hr_agent_rl.engines.factory import available_engines, build_engine
from hr_agent_rl.environments.adapters import adapt_observation
from hr_agent_rl.core.schema import StepObservation


def test_engine_factory_lists_mock_engine():
    assert "mock" in available_engines()


def test_mock_engine_has_description():
    engine = build_engine("mock")
    assert engine.describe()["name"] == "mock"


def test_environment_adapter_formats_observation():
    observation = StepObservation(
        task_id="gaia_001",
        text="Question: capital?",
        available_actions=["tool:search:{\"query\": \"capital of japan\"}"],
        metadata={"answer": "Tokyo"},
    )
    prompt = adapt_observation("gaia", observation)
    assert "task_id=gaia_001" in prompt
