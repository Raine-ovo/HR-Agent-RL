"""Algorithm layer for grouped returns, advantage estimation, and trajectory filtering."""

from hr_agent_rl.algorithms.gigpo_plus import GiGPOPlusAdvantageEstimator
from hr_agent_rl.algorithms.pipeline import AlgorithmPipeline
from hr_agent_rl.algorithms.registry import AlgorithmRegistry

__all__ = ["GiGPOPlusAdvantageEstimator", "AlgorithmPipeline", "AlgorithmRegistry"]
