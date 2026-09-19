"""OpenRouter report generation with ROUGE-L and GREEN/ROUGE evaluators."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import threading
from typing import Any, Mapping

from .budget import StageLedger
from .config import ModelConfig
from .data import Example, Selection
from .green import GreenClient
from .metrics import ScoreComponents, mean_components, rouge_l_f1, score_components
from .openrouter import OpenRouterClient


class EvaluationLimitExceeded(RuntimeError):
    """Raised before starting a full candidate evaluation that cannot fit."""


@dataclass(frozen=True, slots=True)
class ExampleEvaluation:
    example_id: str
    report: str
    scores: ScoreComponents
    error: str | None = None


class RadiologyCompositeEvaluator:
    """Evaluate prompt candidates on one training selection.

    ``evaluate`` is the per-example signature expected by upstream GEPA.
    ``evaluate_candidate`` performs the same calculation over all 20 examples
    for the OpenRouter-native AutoResearch and Meta-Harness ports.
    """

    metric_mode = "green_rouge_composite"

    def __init__(
        self,
        *,
        selection: Selection,
        openrouter_client: OpenRouterClient,
        ledger: StageLedger,
        green_client: GreenClient | None,
        report_max_tokens: int = 512,
        max_example_evals: int | None = None,
        log_path: str | Path | None = None,
        feedback_examples: int = 3,
    ) -> None:
        if report_max_tokens <= 0:
            raise ValueError("report_max_tokens must be positive")
        if max_example_evals is not None and max_example_evals <= 0:
            raise ValueError("max_example_evals must be positive when supplied")
        if feedback_examples <= 0:
            raise ValueError("feedback_examples must be positive")
        if self.metric_mode == "green_rouge_composite" and green_client is None:
            raise ValueError("green_client is required for composite evaluation")
        self.selection = selection
        self.openrouter_client = openrouter_client
        self.ledger = ledger
        self.green_client = green_client
        self.report_max_tokens = report_max_tokens
        self.max_example_evals = max_example_evals
        self.log_path = Path(log_path) if log_path is not None else None
        self.feedback_examples = feedback_examples
        self._example_evals = 0
        self._lock = threading.RLock()
        self._recovery_cache = self._load_recovery_cache()
        self._examples_by_alias = {
            f"example_{index:04d}": example
            for index, example in enumerate(self.selection.examples, start=1)
        }
        self._aliases_by_record_id = {
            example.record_id: alias for alias, example in self._examples_by_alias.items()
        }

    @property
    def example_evals(self) -> int:
        with self._lock:
            return self._example_evals

    @property
    def candidate_evals(self) -> int:
        size = len(self.selection.examples)
        return self.example_evals // size if size else 0

    @property
    def optimization_dataset(self) -> tuple[str, ...]:
        """Opaque GEPA examples that cannot reveal routing identifiers."""

        return tuple(self._examples_by_alias)

    def _resolve_example(self, value: Example | str) -> Example:
        if isinstance(value, Example):
            return value
        try:
            return self._examples_by_alias[value]
        except KeyError as exc:
            raise ValueError(f"unknown optimization example: {value!r}") from exc

    def _example_alias(self, example: Example) -> str:
        return self._aliases_by_record_id[example.record_id]

    def _claim(self, count: int) -> None:
        with self._lock:
            if self.max_example_evals is not None and self._example_evals + count > self.max_example_evals:
                raise EvaluationLimitExceeded(
                    f"{self.selection.name}: {self._example_evals + count} example evaluations "
                    f"would exceed max_evals={self.max_example_evals}"
                )
            self._example_evals += count

    @staticmethod
    def _messages(candidate: str, example: Example) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": candidate},
            {
                "role": "user",
                "content": (
                    f"Keywords: {example.keywords}\n\n"
                    "Generate the radiology report now. Return only the final report."
                ),
            },
        ]

    def _append_log(self, payload: Mapping[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(dict(payload), ensure_ascii=False, default=str) + "\n"
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()

    def _score_report(self, reference: str, report: str) -> ScoreComponents:
        """Compute the composite components for one non-empty report."""

        assert self.green_client is not None
        green = self.green_client.score(reference, report)
        return score_components(
            green=green,
            reference=reference,
            hypothesis=report,
        )

    def _scores_payload(self, components: ScoreComponents) -> dict[str, float]:
        return {
            "green": components.green,
            "rouge_l_f1": components.rouge_l,
            "composite": components.composite,
        }

    def _components_from_scores(self, scores: Mapping[str, Any]) -> ScoreComponents:
        return ScoreComponents(
            green=float(scores["green"]),
            rouge_l=float(scores["rouge_l_f1"]),
            composite=float(scores["composite"]),
        )

    @staticmethod
    def _primary_score(components: ScoreComponents) -> float:
        return components.composite

    def _feedback(self, error: str | None) -> str:
        if error == "empty_candidate":
            return "The proposed prompt was empty; return a non-empty radiology-report instruction prompt."
        if error:
            return "The model returned an empty report; produce a non-empty grounded report."
        return "Improve factual grounding (GREEN) and reference-style overlap (ROUGE-L) together."

    def _accept_recovery_metric(self, row: Mapping[str, Any]) -> bool:
        # Older composite checkpoints predate the explicit metric_mode field.
        return row.get("metric_mode") in {None, self.metric_mode}

    def _load_recovery_cache(self) -> dict[tuple[str, str], dict[str, Any]]:
        """Load completed rows from a previous process for one-time crash recovery.

        Entries written by the current process are deliberately not added to
        this mapping. Consequently, normal repeated stochastic evaluations are
        not cached; only work already durable before a runtime restart is reused.
        """

        recovered: dict[tuple[str, str], dict[str, Any]] = {}
        if self.log_path is None or not self.log_path.is_file():
            return recovered
        with self.log_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError:
                    # A process death can leave only the final JSONL line torn.
                    continue
                if not isinstance(row, Mapping):
                    continue
                if not self._accept_recovery_metric(row):
                    continue
                digest = row.get("candidate_sha256")
                record_id = row.get("record_id")
                scores = row.get("scores")
                if not isinstance(digest, str) or not isinstance(record_id, str):
                    continue
                if not isinstance(scores, Mapping):
                    continue
                try:
                    components = self._components_from_scores(scores)
                except (KeyError, TypeError, ValueError):
                    continue
                recovered[(digest, record_id)] = {
                    "report": str(row.get("report") or ""),
                    "scores": components,
                    "error": str(row["error"]) if row.get("error") else None,
                }
        return recovered

    @staticmethod
    def _candidate_digest(candidate: str) -> str:
        return hashlib.sha256(candidate.encode("utf-8")).hexdigest()

    def _info(
        self,
        *,
        example: Example,
        report: str,
        components: ScoreComponents,
        error: str | None,
        recovered: bool = False,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {
            "metric_mode": self.metric_mode,
            "scores": self._scores_payload(components),
            "Input": {"keywords": example.keywords},
            "Output": report,
            "Expected": example.report,
            "Feedback": self._feedback(error),
        }
        if error:
            info["Error"] = error
        if recovered:
            info["RecoveredFromCheckpoint"] = True
        return info

    def _evaluate_claimed(self, candidate: str, example: Example) -> tuple[float, dict[str, Any]]:
        if not isinstance(candidate, str):
            raise ValueError("candidate prompt must be text")
        if not candidate.strip():
            # An optimizer proposal can be malformed even when the evaluator
            # and provider are healthy. Treat it as a rejected candidate, not
            # an infrastructure failure that aborts the entire paid stage.
            components = ScoreComponents(green=0.0, rouge_l=0.0, composite=0.0)
            info = self._info(
                example=example,
                report="",
                components=components,
                error="empty_candidate",
            )
            self._append_log(
                {
                    "metric_mode": self.metric_mode,
                    "selection": self.selection.name,
                    "record_id": example.record_id,
                    "candidate": "",
                    "candidate_sha256": self._candidate_digest(""),
                    "report": "",
                    "reference": example.report,
                    "scores": info["scores"],
                    "error": "empty_candidate",
                }
            )
            return self._primary_score(components), info
        normalized_candidate = candidate.strip()
        digest = self._candidate_digest(normalized_candidate)
        with self._lock:
            cached = self._recovery_cache.pop((digest, example.record_id), None)
        if cached is not None:
            components = cached["scores"]
            info = self._info(
                example=example,
                report=str(cached["report"]),
                components=components,
                error=cached["error"],
                recovered=True,
            )
            return self._primary_score(components), info

        # Provider/transport failures are infrastructure failures and must
        # abort the stage. Treating them as medical zeroes would bias selection.
        response = self.openrouter_client.complete(
            self._messages(normalized_candidate, example),
            max_tokens=self.report_max_tokens,
            ledger=self.ledger,
            call_type="report_generation",
            metadata={"selection": self.selection.name, "record_id": example.record_id},
        )
        report = response.content.strip()
        choices = response.raw.get("choices")
        first_choice = choices[0] if isinstance(choices, list) and choices else {}
        finish_reason = (
            str(first_choice.get("finish_reason"))
            if isinstance(first_choice, Mapping) and first_choice.get("finish_reason") is not None
            else None
        )

        if not report:
            components = ScoreComponents(green=0.0, rouge_l=0.0, composite=0.0)
            error = "empty_report"
        else:
            # Metric-service failures are infrastructure failures and must not
            # be converted to medical zeroes. The composite implementation
            # invokes GREEN here; the ROUGE-only implementation is local.
            components = self._score_report(example.report, report)
            error = None

        info = self._info(
            example=example,
            report=report,
            components=components,
            error=error,
        )
        info["Generation"] = {
            "finish_reason": finish_reason,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "reasoning_tokens": response.usage.reasoning_tokens,
            "total_tokens": response.usage.total_tokens,
            "cost_usd": str(response.usage.cost),
            "provider": response.provider,
        }
        self._append_log(
            {
                "metric_mode": self.metric_mode,
                "selection": self.selection.name,
                "record_id": example.record_id,
                "candidate": normalized_candidate,
                "candidate_sha256": digest,
                "report": report,
                "reference": example.report,
                "scores": info["scores"],
                "error": error,
                "generation": info["Generation"],
            }
        )
        return self._primary_score(components), info

    def evaluate(self, candidate: str, example: Example | str) -> tuple[float, dict[str, Any]]:
        """Score one report; this is the official GEPA evaluator signature."""

        self._claim(1)
        return self._evaluate_claimed(candidate, self._resolve_example(example))

    def evaluate_candidate(self, candidate: str) -> tuple[float, dict[str, Any]]:
        """Macro-average the exact per-example composite over the selection."""

        return self.evaluate_examples(candidate)

    def evaluate_examples(
        self,
        candidate: str,
        example_ids: list[str] | tuple[str, ...] | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """Evaluate all examples or a declared subset, charging one unit each.

        AutoResearch may use subsets for diagnosis, matching upstream's
        ``eval.sh --ids`` behavior. Winner scores and keep/discard decisions
        still require a full-selection evaluation.
        """

        if example_ids is None:
            examples = self.selection.examples
        else:
            requested = tuple(dict.fromkeys(str(value) for value in example_ids))
            unknown = sorted(set(requested) - set(self._examples_by_alias))
            if unknown:
                raise ValueError(f"unknown example_ids: {unknown}")
            if not requested:
                raise ValueError("example_ids must not be empty")
            examples = tuple(self._examples_by_alias[example_id] for example_id in requested)
        self._claim(len(examples))
        evaluated: list[ExampleEvaluation] = []
        for example in examples:
            score, info = self._evaluate_claimed(candidate, example)
            raw = info["scores"]
            evaluated.append(
                ExampleEvaluation(
                    example_id=self._example_alias(example),
                    report=str(info.get("Output") or ""),
                    scores=self._components_from_scores(raw),
                    error=str(info["Error"]) if info.get("Error") else None,
                )
            )
        return self._aggregate_evaluations(evaluated, examples)

    def _aggregate_evaluations(
        self,
        evaluated: list[ExampleEvaluation],
        examples: tuple[Example, ...],
    ) -> tuple[float, dict[str, Any]]:
        means = mean_components(item.scores for item in evaluated)
        worst = sorted(evaluated, key=lambda item: (self._primary_score(item.scores), item.example_id))[
            : self.feedback_examples
        ]
        examples_by_id = {self._example_alias(example): example for example in examples}
        aggregate = {
            "formula": "mean_i((GREEN_i + ROUGE_L_F1_i) / 2)",
            "mean_green": means.green,
            "mean_rouge_l_f1": means.rouge_l,
            "mean_composite": means.composite,
            "num_examples": len(evaluated),
            "full_selection": len(evaluated) == len(self.selection.examples),
            "per_example_scores": {
                item.example_id: self._primary_score(item.scores) for item in evaluated
            },
            "worst_examples": [
                {
                    "example_id": item.example_id,
                    "green": item.scores.green,
                    "rouge_l_f1": item.scores.rouge_l,
                    "composite": item.scores.composite,
                    "error": item.error,
                    "keywords": examples_by_id[item.example_id].keywords,
                    "generated_report": item.report,
                    "reference_report": examples_by_id[item.example_id].report,
                }
                for item in worst
            ],
        }
        return means.composite, aggregate


class RadiologyRougeEvaluator(RadiologyCompositeEvaluator):
    """Evaluate Phase-1 candidates with stemmed ROUGE-L F1 only.

    This evaluator deliberately has no ``green_client`` argument and never
    calls GREEN. Report generation, example accounting, restart recovery,
    subset evaluation, and actionable worst-example feedback remain identical
    to the composite evaluator.
    """

    metric_mode = "rouge_l_f1"

    def __init__(
        self,
        *,
        selection: Selection,
        openrouter_client: OpenRouterClient,
        ledger: StageLedger,
        report_max_tokens: int = 512,
        max_example_evals: int | None = None,
        log_path: str | Path | None = None,
        feedback_examples: int = 3,
    ) -> None:
        super().__init__(
            selection=selection,
            openrouter_client=openrouter_client,
            ledger=ledger,
            green_client=None,
            report_max_tokens=report_max_tokens,
            max_example_evals=max_example_evals,
            log_path=log_path,
            feedback_examples=feedback_examples,
        )

    def _score_report(self, reference: str, report: str) -> ScoreComponents:
        rouge = rouge_l_f1(reference, report)
        # ScoreComponents remains the internal transport object. All three
        # fields equal the ROUGE scalar so generic ranking paths cannot
        # accidentally reintroduce GREEN or halve the Phase-1 score.
        return ScoreComponents(green=rouge, rouge_l=rouge, composite=rouge)

    def _scores_payload(self, components: ScoreComponents) -> dict[str, float]:
        return {"rouge_l_f1": components.rouge_l}

    def _components_from_scores(self, scores: Mapping[str, Any]) -> ScoreComponents:
        rouge = float(scores["rouge_l_f1"])
        return ScoreComponents(green=rouge, rouge_l=rouge, composite=rouge)

    def _feedback(self, error: str | None) -> str:
        if error == "empty_candidate":
            return "The proposed prompt was empty; return a non-empty radiology-report instruction prompt."
        if error:
            return "The model returned an empty report; produce a non-empty grounded report."
        return (
            "Improve stemmed ROUGE-L F1 against the reference report while remaining grounded "
            "in the supplied keywords."
        )

    def _accept_recovery_metric(self, row: Mapping[str, Any]) -> bool:
        # Never reuse a legacy composite row as a ROUGE-only Phase-1 score.
        return row.get("metric_mode") == self.metric_mode

    def evaluate_candidate(self, candidate: str) -> tuple[float, dict[str, Any]]:
        """Return the arithmetic mean of per-example ROUGE-L F1."""

        return self.evaluate_examples(candidate)

    def _aggregate_evaluations(
        self,
        evaluated: list[ExampleEvaluation],
        examples: tuple[Example, ...],
    ) -> tuple[float, dict[str, Any]]:
        mean_rouge = sum(item.scores.rouge_l for item in evaluated) / len(evaluated)
        worst = sorted(evaluated, key=lambda item: (item.scores.rouge_l, item.example_id))[
            : self.feedback_examples
        ]
        examples_by_id = {self._example_alias(example): example for example in examples}
        aggregate = {
            "formula": "mean_i(ROUGE_L_F1_i)",
            "mean_rouge_l_f1": mean_rouge,
            "num_examples": len(evaluated),
            "full_selection": len(evaluated) == len(self.selection.examples),
            "per_example_scores": {
                item.example_id: item.scores.rouge_l for item in evaluated
            },
            "worst_examples": [
                {
                    "example_id": item.example_id,
                    "rouge_l_f1": item.scores.rouge_l,
                    "error": item.error,
                    "keywords": examples_by_id[item.example_id].keywords,
                    "generated_report": item.report,
                    "reference_report": examples_by_id[item.example_id].report,
                }
                for item in worst
            ],
        }
        return mean_rouge, aggregate


def make_report_client(client: OpenRouterClient) -> OpenRouterClient:
    """Clone the client with reasoning disabled for report generation.

    Optimizer/proposer calls retain the configured high reasoning effort. A
    final report has a short output allowance, so hidden reasoning would
    otherwise consume the allowance and yield an empty report. Model,
    provider, temperature, and top-p remain identical.
    """

    config: ModelConfig = replace(
        client.config,
        reasoning_effort=client.config.report_reasoning_effort,
    )
    return OpenRouterClient(
        config,
        api_key=getattr(client, "_api_key", None),
        transport=getattr(client, "_transport", None),
        metadata_transport=getattr(client, "_metadata_transport", None),
        app_title="Radiology Omni Report Evaluator",
    )


__all__ = [
    "EvaluationLimitExceeded",
    "ExampleEvaluation",
    "RadiologyCompositeEvaluator",
    "RadiologyRougeEvaluator",
    "make_report_client",
]
