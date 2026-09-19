"""Metrics used to compare optimizer candidates.

The experiment's scalar objective is the unweighted arithmetic mean of GREEN
and ROUGE-L F1.  Keeping the two components in the public result prevents an
optimizer from hiding a regression in either constituent metric.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
import threading
from typing import Any, Iterable, Protocol


class MetricError(ValueError):
    """Raised when a metric value or dependency violates the metric contract."""


class RougeScorerProtocol(Protocol):
    def score(self, target: str, prediction: str) -> dict[str, Any]: ...


_ROUGE_SCORER: RougeScorerProtocol | None = None
_ROUGE_SCORER_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class ScoreComponents:
    """The complete objective for one generated/reference report pair."""

    green: float
    rouge_l: float
    composite: float


def _unit_score(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise MetricError(f"{name} must be a real number, got {type(value).__name__}")
    score = float(value)
    if not math.isfinite(score):
        raise MetricError(f"{name} must be finite, got {score!r}")
    if not 0.0 <= score <= 1.0:
        raise MetricError(f"{name} must be in [0, 1], got {score!r}")
    return score


def _default_rouge_scorer() -> RougeScorerProtocol:
    global _ROUGE_SCORER
    if _ROUGE_SCORER is None:
        with _ROUGE_SCORER_LOCK:
            if _ROUGE_SCORER is None:
                try:
                    from rouge_score import rouge_scorer
                except ImportError as exc:  # pragma: no cover - environment-specific
                    raise MetricError(
                        "ROUGE-L requires the 'rouge-score' package; install project dependencies"
                    ) from exc
                _ROUGE_SCORER = rouge_scorer.RougeScorer(
                    ["rougeL"],
                    use_stemmer=True,
                )
    return _ROUGE_SCORER


def rouge_l_f1(
    reference: str,
    hypothesis: str,
    *,
    scorer: RougeScorerProtocol | None = None,
) -> float:
    """Compute stemmed ROUGE-L F1 using ``rouge-score``.

    ``scorer`` is injectable so unit tests and offline validation do not need
    to load optional metric dependencies.
    """

    if not isinstance(reference, str) or not isinstance(hypothesis, str):
        raise MetricError("reference and hypothesis must both be strings")
    active_scorer = scorer or _default_rouge_scorer()
    try:
        result = active_scorer.score(reference, hypothesis)
        rouge_result = result["rougeL"]
        value = rouge_result.fmeasure
    except (KeyError, AttributeError, TypeError) as exc:
        raise MetricError("ROUGE scorer returned an invalid rougeL result") from exc
    return _unit_score(value, "ROUGE-L F1")


def composite_score(green: Real, rouge_l: Real) -> float:
    """Return the experiment objective: ``(GREEN + ROUGE-L F1) / 2``."""

    green_value = _unit_score(green, "GREEN")
    rouge_value = _unit_score(rouge_l, "ROUGE-L F1")
    return (green_value + rouge_value) / 2.0


def score_components(
    *,
    green: Real,
    reference: str,
    hypothesis: str,
    scorer: RougeScorerProtocol | None = None,
) -> ScoreComponents:
    """Compute and retain GREEN, ROUGE-L and their composite."""

    green_value = _unit_score(green, "GREEN")
    rouge_value = rouge_l_f1(reference, hypothesis, scorer=scorer)
    return ScoreComponents(
        green=green_value,
        rouge_l=rouge_value,
        composite=composite_score(green_value, rouge_value),
    )


def mean_components(values: Iterable[ScoreComponents]) -> ScoreComponents:
    """Macro-average per-example components for candidate selection."""

    items = tuple(values)
    if not items:
        raise MetricError("Cannot average an empty collection of metric values")
    green = sum(_unit_score(item.green, "GREEN") for item in items) / len(items)
    rouge_l = sum(_unit_score(item.rouge_l, "ROUGE-L F1") for item in items) / len(items)
    return ScoreComponents(
        green=green,
        rouge_l=rouge_l,
        composite=composite_score(green, rouge_l),
    )
