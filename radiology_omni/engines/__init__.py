"""Optimizer engines used by the radiology Omni composition."""

from .autoresearch import AutoResearchEngine
from .meta_harness import MetaHarnessEngine
from .openrouter_agent import CandidateEvaluator, EngineResult, OpenRouterClientProtocol

__all__ = [
    "AutoResearchEngine",
    "CandidateEvaluator",
    "EngineResult",
    "MetaHarnessEngine",
    "OpenRouterClientProtocol",
]

