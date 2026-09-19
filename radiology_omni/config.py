"""Configuration defaults and validation for the radiology Omni pipeline.

Secrets deliberately do not belong in these dataclasses.  The OpenRouter API key
is read by :mod:`radiology_omni.openrouter` at request time (or supplied directly
to its client) and must never be serialized into a run manifest.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any, Mapping


DEFAULT_SELECTIONS: tuple[str, ...] = (
    "CTH_R1",
    "CTH_R2",
    "CTH_R3",
    "CTH_R4",
    "CXR_R1",
    "CXR_R2",
    "CXR_R3",
    "CXR_R4",
)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """OpenRouter model and sampling settings shared by all Omni engines."""

    model: str = "deepseek/deepseek-v4-pro"
    base_url: str = "https://openrouter.ai/api/v1"
    provider: str = "DeepSeek"
    allow_fallbacks: bool = False
    require_parameters: bool = True
    temperature: float = 0.7
    top_p: float = 0.9
    reasoning_effort: str = "high"
    report_reasoning_effort: str = "none"
    proposer_max_tokens: int = 32_768
    report_max_tokens: int = 512
    context_window: int = 1_048_576
    request_timeout_seconds: float = 600.0

    # Pinned first-party DeepSeek prices used for conservative pre-reservation.
    # The provider-reported cost remains authoritative after a request returns.
    input_usd_per_million: float = 0.435
    output_usd_per_million: float = 0.87

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if not self.base_url.startswith(("https://", "http://")):
            raise ValueError("base_url must be an HTTP(S) URL")
        if not self.provider.strip():
            raise ValueError("provider must not be empty")
        if not self.reasoning_effort.strip() or not self.report_reasoning_effort.strip():
            raise ValueError("reasoning effort settings must not be empty")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.proposer_max_tokens <= 0 or self.report_max_tokens <= 0:
            raise ValueError("output-token ceilings must be positive")
        if self.proposer_max_tokens > self.context_window:
            raise ValueError("proposer_max_tokens cannot exceed context_window")
        if self.request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be positive")
        if self.input_usd_per_million < 0 or self.output_usd_per_million < 0:
            raise ValueError("model prices cannot be negative")


@dataclass(frozen=True, slots=True)
class BudgetConfig:
    """Matched-budget limits for the complete eight-selection Omni campaign.

    One selection runs three Phase-1 engine stages and one fresh Phase-2
    continuation stage.  The 4M-token campaign budget is divided equally over
    eight selections and four stages: 125k tokens per stage, 500k per
    selection, and 4M for the complete campaign.
    """

    campaign_tokens: int = 4_000_000
    campaign_usd: float = 3.50
    per_selection_tokens: int = 500_000
    per_selection_usd: float = 0.4375
    per_engine_stage_tokens: int = 125_000
    per_engine_stage_usd: float = 0.109375
    # Preserve the original 85%-100% required utilization band at the corrected
    # 125k stage scale.  Across 32 stages, this yields 3.4M-4.0M tokens.
    minimum_stage_tokens: int = 106_250
    # Deliberately non-binding for this protocol.  The shared token/USD ledger,
    # not an example-count ceiling, is the governing stage stop condition.
    max_evals: int = 1_000_000
    phase1_engine_count: int = 3
    continuation_stage_count: int = 1

    def validate_for(self, selection_count: int) -> None:
        if selection_count <= 0:
            raise ValueError("selection_count must be positive")
        if self.campaign_tokens <= 0 or self.campaign_usd <= 0:
            raise ValueError("campaign budget limits must be positive")
        if self.per_selection_tokens <= 0 or self.per_selection_usd <= 0:
            raise ValueError("per-selection budget limits must be positive")
        if self.per_engine_stage_tokens <= 0 or self.per_engine_stage_usd <= 0:
            raise ValueError("per-engine-stage limits must be positive")
        if self.minimum_stage_tokens <= 0:
            raise ValueError("minimum_stage_tokens must be positive")
        if self.minimum_stage_tokens > self.per_engine_stage_tokens:
            raise ValueError(
                "minimum_stage_tokens cannot exceed per_engine_stage_tokens"
            )
        if self.max_evals <= 0:
            raise ValueError("max_evals must be positive")
        stage_count = self.phase1_engine_count + self.continuation_stage_count
        if self.per_engine_stage_tokens * stage_count != self.per_selection_tokens:
            raise ValueError("per-selection token budget must equal its four engine stages")
        if abs(self.per_engine_stage_usd * stage_count - self.per_selection_usd) > 1e-12:
            raise ValueError("per-selection USD budget must equal its four engine stages")
        if self.per_selection_tokens * selection_count != self.campaign_tokens:
            raise ValueError(
                "campaign token budget must equal the allocation across all configured selections"
            )
        if abs(self.per_selection_usd * selection_count - self.campaign_usd) > 1e-12:
            raise ValueError(
                "campaign USD budget must equal the allocation across all configured selections"
            )

    def total_for(self, selection_count: int) -> tuple[int, Decimal]:
        """Return the proportional caps for a requested selection subset."""

        if selection_count <= 0:
            raise ValueError("selection_count must be positive")
        tokens = self.per_selection_tokens * selection_count
        usd = Decimal(str(self.per_selection_usd)) * selection_count
        if tokens > self.campaign_tokens or usd > Decimal(str(self.campaign_usd)):
            raise ValueError("requested selections exceed the configured campaign budget")
        return tokens, usd


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Top-level reproducible configuration, excluding credentials and paths."""

    model: ModelConfig = field(default_factory=ModelConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    selections: tuple[str, ...] = DEFAULT_SELECTIONS
    engines: tuple[str, ...] = ("gepa", "autoresearch", "meta_harness")
    optimization_metric_name: str = "mean_rouge_l_f1"
    selection_metric_name: str = "mean_green_rouge_l_f1"
    selection_green_weight: float = 0.5
    selection_rouge_weight: float = 0.5
    rouge_use_stemmer: bool = True
    random_seed: int = 20260801

    def __post_init__(self) -> None:
        if not self.selections or len(set(self.selections)) != len(self.selections):
            raise ValueError("selections must be non-empty and unique")
        if tuple(self.engines) != ("gepa", "autoresearch", "meta_harness"):
            raise ValueError("Phase 1 engines must be GEPA, AutoResearch, and Meta-Harness")
        if self.selection_green_weight < 0 or self.selection_rouge_weight < 0:
            raise ValueError("selection metric weights cannot be negative")
        if abs(self.selection_green_weight + self.selection_rouge_weight - 1.0) > 1e-12:
            raise ValueError("selection GREEN and ROUGE weights must sum to 1")
        if self.optimization_metric_name != "mean_rouge_l_f1":
            raise ValueError("the optimizer-loop metric is fixed to mean_rouge_l_f1")
        if self.selection_metric_name != "mean_green_rouge_l_f1":
            raise ValueError("the cross-engine selection metric is fixed to mean_green_rouge_l_f1")
        if self.selection_green_weight != 0.5 or self.selection_rouge_weight != 0.5:
            raise ValueError("the selection GREEN and ROUGE-L weights are fixed at 0.5")
        if self.rouge_use_stemmer is not True:
            raise ValueError("the preregistered ROUGE-L metric requires stemming")
        self.budget.validate_for(len(self.selections))

    def to_dict(self) -> dict[str, Any]:
        """Return a manifest-safe dictionary (there are intentionally no secrets)."""

        payload = asdict(self)
        payload["selections"] = list(self.selections)
        payload["engines"] = list(self.engines)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PipelineConfig":
        """Load the strict, manifest-shaped JSON configuration."""

        allowed = {
            "model",
            "budget",
            "selections",
            "engines",
            "optimization_metric_name",
            "selection_metric_name",
            "selection_green_weight",
            "selection_rouge_weight",
            "rouge_use_stemmer",
            "random_seed",
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"unknown pipeline configuration fields: {unknown}")
        model_payload = payload.get("model", {})
        budget_payload = payload.get("budget", {})
        if not isinstance(model_payload, Mapping) or not isinstance(budget_payload, Mapping):
            raise ValueError("model and budget configuration values must be objects")
        values = dict(payload)
        values["model"] = ModelConfig(**dict(model_payload))
        values["budget"] = BudgetConfig(**dict(budget_payload))
        if "selections" in values:
            if not isinstance(values["selections"], (list, tuple)):
                raise ValueError("selections must be an array of strings")
            if not all(isinstance(item, str) for item in values["selections"]):
                raise ValueError("every selection must be a string")
            values["selections"] = tuple(values["selections"])
        if "engines" in values:
            if not isinstance(values["engines"], (list, tuple)):
                raise ValueError("engines must be an array of strings")
            if not all(isinstance(item, str) for item in values["engines"]):
                raise ValueError("every engine must be a string")
            values["engines"] = tuple(values["engines"])
        return cls(**values)


# A concise compatibility name for callers that refer to the experiment as Omni.
OmniConfig = PipelineConfig
OpenRouterConfig = ModelConfig


__all__ = [
    "BudgetConfig",
    "DEFAULT_SELECTIONS",
    "ModelConfig",
    "OmniConfig",
    "OpenRouterConfig",
    "PipelineConfig",
]
