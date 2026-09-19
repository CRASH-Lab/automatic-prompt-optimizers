"""Matched-budget Omni optimization for radiology report prompts.

The public package is intentionally light to import: GPU and optimizer
dependencies are loaded only by the commands that need them.
"""

from .config import BudgetConfig, ModelConfig, OmniConfig, PipelineConfig

__all__ = ["BudgetConfig", "ModelConfig", "OmniConfig", "PipelineConfig"]

__version__ = "0.1.0"
