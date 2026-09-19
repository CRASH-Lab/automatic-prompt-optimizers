"""Adapter for the pinned upstream GEPA ``optimize_anything`` engine."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
from pathlib import Path
import sys
import threading
from typing import Any, Mapping, Sequence

from .budget import BudgetExceeded, StageLedger
from .engines import EngineResult
from .evaluator import RadiologyRougeEvaluator
from .openrouter import OpenRouterClient


PINNED_GEPA_COMMIT = "e121bfd4762b9c8f32ba4ad12ec3183b79f4f8e1"


def _verify_installed_commit() -> None:
    """Fail closed unless pip metadata proves the exact audited VCS commit."""

    distributions = importlib.metadata.packages_distributions().get("gepa", [])
    observed: list[str] = []
    for distribution_name in distributions:
        distribution = importlib.metadata.distribution(distribution_name)
        raw = distribution.read_text("direct_url.json")
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        vcs = payload.get("vcs_info") if isinstance(payload, Mapping) else None
        commit = vcs.get("commit_id") if isinstance(vcs, Mapping) else None
        if isinstance(commit, str):
            observed.append(commit)
            if commit.casefold() == PINNED_GEPA_COMMIT.casefold():
                return
    raise ImportError(
        "Installed GEPA cannot be verified at the required commit "
        f"{PINNED_GEPA_COMMIT}; observed VCS commits: {observed or ['none']}"
    )


def import_official_gepa(workspace_root: str | Path) -> Any:
    """Import the installed package without being shadowed by root ``gepa.py``."""

    workspace = Path(workspace_root).resolve()
    local_module = (workspace / "gepa.py").resolve()
    loaded = sys.modules.get("gepa")
    loaded_file = Path(getattr(loaded, "__file__", "") or ".").resolve() if loaded else None
    if loaded_file == local_module:
        for name in tuple(sys.modules):
            if name == "gepa" or name.startswith("gepa."):
                del sys.modules[name]

    original_path = list(sys.path)
    try:
        sys.path[:] = [
            entry
            for entry in sys.path
            if Path(entry or ".").resolve() != workspace
        ]
        package = importlib.import_module("gepa")
        module = importlib.import_module("gepa.optimize_anything")
    finally:
        sys.path[:] = original_path

    package_file = Path(getattr(package, "__file__", "") or ".").resolve()
    if package_file == local_module or not hasattr(package, "__path__"):
        raise ImportError(
            "The repository's legacy gepa.py shadowed the installed GEPA package. "
            "Run through `python -m radiology_omni` after installing the pinned package."
        )
    _verify_installed_commit()
    return module


class BudgetedReflectionLM:
    """GEPA LanguageModel callable backed by the shared stage ledger."""

    def __init__(
        self,
        *,
        client: OpenRouterClient,
        ledger: StageLedger,
        max_output_tokens: int,
        selection: str,
    ) -> None:
        self.client = client
        self.ledger = ledger
        self.max_output_tokens = max_output_tokens
        self.selection = selection
        self._total_cost = 0.0
        self._total_tokens_in = 0
        self._total_tokens_out = 0
        self._lock = threading.Lock()

    @property
    def total_cost(self) -> float:
        with self._lock:
            return self._total_cost

    @property
    def total_tokens_in(self) -> int:
        with self._lock:
            return self._total_tokens_in

    @property
    def total_tokens_out(self) -> int:
        with self._lock:
            return self._total_tokens_out

    def __call__(self, prompt: str | Sequence[Mapping[str, Any]]) -> str:
        if isinstance(prompt, str):
            messages: Sequence[Mapping[str, Any]] = ({"role": "user", "content": prompt},)
        else:
            messages = prompt
        try:
            response = self.client.complete(
                messages,
                max_tokens=self.max_output_tokens,
                ledger=self.ledger,
                call_type="gepa_reflection",
                metadata={"selection": self.selection},
            )
        except BudgetExceeded:
            # Upstream GEPA isolates reflection failures and otherwise retries
            # forever without incrementing metric calls. Mark its independent
            # reflection-cost stopper as exhausted so the next loop boundary
            # terminates cleanly and run_gepa can return the saved best state.
            with self._lock:
                self._total_cost = max(self._total_cost, float(self.ledger.cost_limit_usd))
            raise
        with self._lock:
            self._total_cost += float(response.usage.cost)
            self._total_tokens_in += response.usage.prompt_tokens
            self._total_tokens_out += response.usage.completion_tokens
        return response.content


def _result_from_saved_state(run_dir: Path, *, seed: int) -> EngineResult | None:
    state_path = run_dir / "gepa_state.bin"
    if not state_path.exists():
        return None
    state_module = importlib.import_module("gepa.core.state")
    result_module = importlib.import_module("gepa.core.result")
    state = state_module.GEPAState.load(str(run_dir))
    result = result_module.GEPAResult.from_state(
        state,
        run_dir=str(run_dir),
        seed=seed,
        str_candidate_key="current_candidate",
    )
    score = float(result.val_aggregate_scores[result.best_idx])
    candidate = result.best_candidate
    if isinstance(candidate, Mapping):
        candidate = next(iter(candidate.values()), "")
    return EngineResult(
        best_candidate=str(candidate),
        best_score=score,
        metadata={"recovered_from_gepa_state": True, "total_evals": state.total_num_evals},
    )


def run_gepa(
    *,
    workspace_root: str | Path,
    seed_candidate: str,
    evaluator: RadiologyRougeEvaluator,
    client: OpenRouterClient,
    ledger: StageLedger,
    objective: str,
    background: str,
    run_dir: str | Path,
    output_dir: str | Path,
    max_evals: int,
    proposer_max_tokens: int,
    seed: int,
) -> EngineResult:
    """Run exactly the upstream GEPA engine and normalize its result."""

    module = import_official_gepa(workspace_root)
    run_path = Path(run_dir)
    output_path = Path(output_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    output_path.mkdir(parents=True, exist_ok=True)
    reflection_lm = BudgetedReflectionLM(
        client=client,
        ledger=ledger,
        max_output_tokens=proposer_max_tokens,
        selection=evaluator.selection.name,
    )
    config = module.OptimizeAnythingConfig(
        engine="gepa",
        name="radiology-keywords-only",
        max_evals=max_evals,
        # Upstream caps proposer dollars only. This is a secondary guard; the
        # shared raw-token/USD ledger remains authoritative for every call.
        max_token_cost=float(ledger.cost_limit_usd),
        max_concurrency=1,
        output_dir=output_path,
        run_dir=run_path,
        engine_config={
            "engine": {
                "seed": seed,
                "parallel": False,
                "max_workers": 1,
                "cache_evaluation": False,
                "frontier_type": "hybrid",
                "acceptance_criterion": "strict_improvement",
                "write_agent_state": True,
            },
            "reflection": {
                "reflection_lm": reflection_lm,
                "reflection_minibatch_size": 3,
            },
            "merge": None,
            "refiner": None,
        },
    )
    try:
        result = module.optimize_anything(
            seed_candidate,
            evaluator=evaluator.evaluate,
            dataset=list(evaluator.optimization_dataset),
            objective=objective,
            background=background,
            config=config,
        )
    except BudgetExceeded:
        recovered = _result_from_saved_state(run_path, seed=seed)
        if recovered is None:
            raise
        return recovered

    metadata = {
        "engine": "gepa",
        "total_evals": int(getattr(result, "total_evals", 0) or 0),
        "reflection_cost_usd": reflection_lm.total_cost,
        "reflection_prompt_tokens": reflection_lm.total_tokens_in,
        "reflection_completion_tokens": reflection_lm.total_tokens_out,
        "upstream_commit": PINNED_GEPA_COMMIT,
    }
    candidate = result.best_candidate
    if isinstance(candidate, Mapping):
        candidate = next(iter(candidate.values()), "")
    return EngineResult(
        best_candidate=str(candidate),
        best_score=float(result.best_score),
        metadata=metadata,
    )


__all__ = [
    "BudgetedReflectionLM",
    "PINNED_GEPA_COMMIT",
    "import_official_gepa",
    "run_gepa",
]
