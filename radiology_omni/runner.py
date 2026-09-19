"""Split Omni orchestration for eight radiology prompt tasks.

Phase 1 optimizes with the same stemmed ROUGE-L metric as the legacy
``gepa.py`` experiment.  It deliberately exports all three engine candidates
without naming a winner.  A later matched GREEN/ROUGE re-score supplies the
cross-engine decision before Phase 2 can start.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from .budget import Reservation, StageLedger
from .checkpoint import CheckpointStore, atomic_write_json, read_json
from .config import PipelineConfig
from .data import Selection, load_training_selections
from .engines import AutoResearchEngine, EngineResult, MetaHarnessEngine
from .evaluator import RadiologyRougeEvaluator, make_report_client
from .gepa_engine import PINNED_GEPA_COMMIT, import_official_gepa, run_gepa
from .openrouter import OpenRouterClient


ENGINE_ORDER: tuple[str, ...] = ("gepa", "autoresearch", "meta_harness")
COMPLETION_GUARD_VERSION = 1
INPUT_SCHEMA_VERSION = "keywords_only_v1"
LEGACY_PROMPT_OPTIMISERS_COMMIT = "a1fc41bd8edf0f51732e1e000c5dc20f2fd06f5c"
LEGACY_GEPA_BLOB_SHA = "3d5b458fbdaf37255e11162c844bd3221774fd40"
SEED_PROMPT = (
    "You are a seasoned radiology reporting assistant.\n"
    "Generate a clean radiology report using only the supplied keywords. "
    "Return only the final report."
)
# OBJECTIVE is the only task-framing text given to the optimizer agents. It is
# required: AutoResearchEngine.run and MetaHarnessEngine.run both raise
# ValueError on an empty objective, so this cannot be blank.
OBJECTIVE = (
    "Maximize mean stemmed ROUGE-L F1 between generated and reference radiology reports."
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _identity_payload(
    workspace_root: Path,
    dataset_root: Path,
    config: PipelineConfig,
) -> dict[str, Any]:
    """Fingerprint every immutable input that makes a resumed run comparable."""

    dataset_files = sorted(path for path in dataset_root.rglob("*_train.jsonl") if path.is_file())
    source_files = sorted(path for path in (workspace_root / "radiology_omni").rglob("*.py") if path.is_file())
    for filename in (
        "pyproject.toml",
        "requirements-omni-colab.txt",
        "requirements-omni-local.txt",
    ):
        path = workspace_root / filename
        if path.is_file():
            source_files.append(path)
    return {
        "method": "omni_parallel_rouge_then_composite_vote_continue",
        "input_schema_version": INPUT_SCHEMA_VERSION,
        "config": config.to_dict(),
        "gepa_commit": PINNED_GEPA_COMMIT,
        "legacy_metric_provenance": {
            "repository": "CRASH-Lab/prompt-optimisers",
            "commit": LEGACY_PROMPT_OPTIMISERS_COMMIT,
            "path": "gepa.py",
            "blob_sha": LEGACY_GEPA_BLOB_SHA,
            "metric": "stemmed ROUGE-L F1",
        },
        "dataset_files": {
            path.relative_to(dataset_root).as_posix(): _sha256(path) for path in dataset_files
        },
        "implementation_files": {
            path.relative_to(workspace_root).as_posix(): _sha256(path)
            for path in sorted(set(source_files))
        },
    }


def _identity_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _canonical_candidate(candidate: str) -> str:
    text = str(candidate).strip()
    if not text:
        raise ValueError("optimizer returned an empty candidate")
    return text


def _candidate_sha256(candidate: str) -> str:
    return hashlib.sha256(_canonical_candidate(candidate).encode("utf-8")).hexdigest()


def _assert_stage_ledger_within_caps(
    payload: Mapping[str, Any],
    *,
    label: str,
    minimum_tokens: int = 0,
) -> tuple[int, Decimal]:
    """Return charged/reserved spend after checking one stage independently.

    ``minimum_tokens`` is zero for forensic cap-only callers and the configured
    utilization floor when deciding whether an optimizer stage is complete.
    """

    try:
        token_limit = int(payload["token_limit"])
        cost_limit = Decimal(str(payload["cost_limit_usd"]))
        used_tokens = int(payload.get("used_tokens", 0))
        used_cost = Decimal(str(payload.get("used_cost_usd", "0")))
        reservations = list(payload.get("reservations") or [])
        reserved_tokens = sum(int(row.get("reserved_tokens", 0)) for row in reservations)
        reserved_cost = sum(
            (Decimal(str(row.get("reserved_cost_usd", "0"))) for row in reservations),
            Decimal(0),
        )
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        raise RuntimeError(f"malformed stage ledger: {label}") from exc

    if minimum_tokens < 0 or minimum_tokens > token_limit:
        raise RuntimeError(
            f"invalid minimum token utilization for {label}: "
            f"{minimum_tokens}/{token_limit}"
        )
    values = (token_limit, cost_limit, used_tokens, used_cost, reserved_tokens, reserved_cost)
    if any(value < 0 for value in values):
        raise RuntimeError(f"stage ledger contains a negative budget value: {label}")
    charged_tokens = used_tokens + reserved_tokens
    charged_cost = used_cost + reserved_cost
    if charged_tokens > token_limit or charged_cost > cost_limit:
        raise RuntimeError(
            f"stage ledger exceeds its own cap: {label}: "
            f"{charged_tokens}/{token_limit} tokens, ${charged_cost}/${cost_limit}"
        )
    if charged_tokens < minimum_tokens:
        raise RuntimeError(
            f"stage ledger is below minimum token utilization: {label}: "
            f"{charged_tokens}/{minimum_tokens} required tokens "
            f"({token_limit} hard maximum)"
        )
    return charged_tokens, charged_cost


class SnapshottingStageLedger(StageLedger):
    """Persist after every reservation/finalization for interruption safety.

    A reservation found in a restart checkpoint is conservatively charged at
    its full reserved token/cost amount. The remote request may already have
    completed before the runtime died, so releasing it could violate the cap.
    """

    def __init__(self, *, snapshot_path: str | Path, **kwargs: Any) -> None:
        self.snapshot_path = Path(snapshot_path)
        super().__init__(**kwargs)
        existing = read_json(self.snapshot_path, None)
        if existing is not None:
            recovered = dict(existing)
            reservations = list(recovered.get("reservations") or [])
            if reservations:
                recovered["used_tokens"] = int(recovered.get("used_tokens", 0)) + sum(
                    int(item["reserved_tokens"]) for item in reservations
                )
                recovered["used_cost_usd"] = str(
                    Decimal(str(recovered.get("used_cost_usd", "0")))
                    + sum(
                        (Decimal(str(item["reserved_cost_usd"])) for item in reservations),
                        Decimal(0),
                    )
                )
                recovered["reservations"] = []
                recovered["recovered_inflight_as_spent"] = len(reservations)
                recovered["forfeited_calls"] = int(recovered.get("forfeited_calls", 0)) + len(
                    reservations
                )
            self.restore(recovered, release_inflight=True)
            self._persist(extra={"recovered_inflight_as_spent": len(reservations)})
        else:
            self._persist()

    def _persist(self, *, extra: Mapping[str, Any] | None = None) -> None:
        payload = self.snapshot()
        payload.update(dict(extra or {}))
        atomic_write_json(self.snapshot_path, payload)

    def reserve(self, **kwargs: Any) -> Reservation:
        reservation = super().reserve(**kwargs)
        self._persist()
        return reservation

    def commit(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return super().commit(*args, **kwargs)
        finally:
            self._persist()

    def rollback(self, *args: Any, **kwargs: Any) -> None:
        try:
            super().rollback(*args, **kwargs)
        finally:
            self._persist()

    def forfeit(self, *args: Any, **kwargs: Any) -> None:
        try:
            super().forfeit(*args, **kwargs)
        finally:
            self._persist()


def choose_winner(results: Mapping[str, EngineResult]) -> tuple[str, EngineResult]:
    """Implement upstream ``optimize_best_of``: argmax best_score.

    Mapping iteration follows ``ENGINE_ORDER`` and Python ``max`` retains the
    first item on an exact tie, making the tie rule deterministic.
    """

    missing = [name for name in ENGINE_ORDER if name not in results]
    if missing:
        raise ValueError(f"cannot choose winner; missing engines: {missing}")
    name = max(ENGINE_ORDER, key=lambda engine: results[engine].best_score)
    return name, results[name]


class OmniRunner:
    """Run three ROUGE-guided searches, then a separately selected continuation."""

    def __init__(
        self,
        *,
        workspace_root: str | Path,
        dataset_root: str | Path,
        output_root: str | Path,
        config: PipelineConfig | None = None,
        api_key: str | None = None,
        resume: bool = True,
        phase1_parallel: bool = True,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.dataset_root = Path(dataset_root).resolve()
        self.output_root = Path(output_root).resolve()
        self.config = config or PipelineConfig()
        self.resume = resume
        self.phase1_parallel = phase1_parallel
        if not resume and self.output_root.exists() and any(self.output_root.iterdir()):
            raise FileExistsError(
                f"--no-resume requires a new or empty output directory: {self.output_root}"
            )
        self.client = OpenRouterClient(self.config.model, api_key=api_key)
        self.report_client = make_report_client(self.client)
        self.store = CheckpointStore(self.output_root / "checkpoints")
        self.output_root.mkdir(parents=True, exist_ok=True)

    def _stage_key(self, phase: str, engine: str, selection: str) -> str:
        return f"{phase}/{engine}/{selection}"

    def _stage_dir(self, phase: str, engine: str, selection: str) -> Path:
        return self.output_root / "stages" / phase / engine / selection

    def _assert_stage_topology(self, phase: str, engine: str, selection: str) -> None:
        if phase not in {"phase1", "phase2"}:
            raise ValueError(f"unknown phase: {phase}")
        if engine not in ENGINE_ORDER:
            raise ValueError(f"unknown engine: {engine}")
        if selection not in self.config.selections:
            raise ValueError(f"unknown selection: {selection}")
        if phase == "phase2":
            conflicts = []
            for other in ENGINE_ORDER:
                other_dir = self._stage_dir("phase2", other, selection)
                if other != engine and other_dir.exists() and any(other_dir.iterdir()):
                    conflicts.append(other)
            if conflicts:
                raise RuntimeError(
                    f"{selection} already has Phase-2 state for {conflicts}; refusing a second "
                    "continuation engine because it would exceed the four-stage topology"
                )

    def _ledger(self, phase: str, engine: str, selection: str) -> SnapshottingStageLedger:
        self._assert_stage_topology(phase, engine, selection)
        stage_dir = self._stage_dir(phase, engine, selection)
        stage_dir.mkdir(parents=True, exist_ok=True)
        budget = self.config.budget
        model = self.config.model
        return SnapshottingStageLedger(
            snapshot_path=stage_dir / "ledger.json",
            token_limit=budget.per_engine_stage_tokens,
            cost_limit_usd=budget.per_engine_stage_usd,
            name=f"{phase}.{engine}.{selection}",
            input_usd_per_million=model.input_usd_per_million,
            output_usd_per_million=model.output_usd_per_million,
            jsonl_path=stage_dir / "usage.jsonl",
        )

    def _load_completed(
        self,
        phase: str,
        engine: str,
        selection: str,
        *,
        seed_candidate_sha256: str,
    ) -> EngineResult | None:
        if not self.resume:
            return None
        return self._read_completed_stage(
            phase,
            engine,
            selection,
            seed_candidate_sha256=seed_candidate_sha256,
            required=False,
        )

    def _read_completed_stage(
        self,
        phase: str,
        engine: str,
        selection: str,
        *,
        seed_candidate_sha256: str,
        required: bool,
    ) -> EngineResult | None:
        """Read and identity-check one immutable completed stage result.

        ``required=True`` is used by the Phase-2-only entry point.  It never
        infers a winner from a partial Phase 1 and never re-runs Phase 1.
        """

        key = self._stage_key(phase, engine, selection)
        result_path = self._stage_dir(phase, engine, selection) / "result.json"
        if not self.store.is_complete(key) or not result_path.is_file():
            if required:
                raise RuntimeError(
                    f"Phase 2 requires a completed Phase-1 artifact for {key}: {result_path}"
                )
            return None
        marker = self.store.completion(key, {})
        marker_metadata = dict(marker.get("metadata") or {}) if isinstance(marker, Mapping) else {}
        marker_is_guarded = (
            int(marker_metadata.get("completion_guard_version", 0))
            == COMPLETION_GUARD_VERSION
            and int(marker_metadata.get("minimum_stage_tokens", -1))
            == self.config.budget.minimum_stage_tokens
            and int(marker_metadata.get("used_tokens", -1))
            >= self.config.budget.minimum_stage_tokens
        )
        if not marker_is_guarded:
            message = (
                f"completion marker does not attest to the configured token floor for {key}; "
                "the saved engine state must be resumed"
            )
            if required:
                raise RuntimeError(message)
            print(f"RESUME_UNDERFILLED {phase} {engine} {selection}")
            return None
        ledger_path = self._stage_dir(phase, engine, selection) / "ledger.json"
        if not ledger_path.is_file():
            raise RuntimeError(f"completed stage is missing its ledger: {ledger_path}")
        ledger_payload = read_json(ledger_path)
        if int(ledger_payload.get("token_limit", -1)) != self.config.budget.per_engine_stage_tokens:
            raise RuntimeError(f"completed stage token limit mismatch: {ledger_path}")
        if Decimal(str(ledger_payload.get("cost_limit_usd", "-1"))) != Decimal(
            str(self.config.budget.per_engine_stage_usd)
        ):
            raise RuntimeError(f"completed stage USD limit mismatch: {ledger_path}")
        _assert_stage_ledger_within_caps(
            ledger_payload,
            label=ledger_path.relative_to(self.output_root).as_posix(),
            minimum_tokens=self.config.budget.minimum_stage_tokens,
        )
        payload = read_json(result_path)
        expected = {
            "phase": phase,
            "engine": engine,
            "selection": selection,
            "seed_candidate_sha256": seed_candidate_sha256,
        }
        mismatched = {
            name: (payload.get(name), value)
            for name, value in expected.items()
            if payload.get(name) != value
        }
        if mismatched:
            raise RuntimeError(f"completed stage identity mismatch for {key}: {mismatched}")
        score = float(payload["best_score"])
        if not math.isfinite(score):
            raise RuntimeError(f"completed stage has a non-finite score: {result_path}")
        return EngineResult(
            best_candidate=str(payload["best_candidate"]),
            best_score=score,
            metadata=dict(payload.get("metadata") or {}),
        )

    def _run_stage(
        self,
        *,
        phase: str,
        engine: str,
        selection: Selection,
        seed_candidate: str,
    ) -> EngineResult:
        self._assert_stage_topology(phase, engine, selection.name)
        seed_digest = hashlib.sha256(seed_candidate.encode("utf-8")).hexdigest()
        completed = self._load_completed(
            phase,
            engine,
            selection.name,
            seed_candidate_sha256=seed_digest,
        )
        if completed is not None:
            print(f"RESUME_SKIP {phase} {engine} {selection.name} score={completed.best_score:.6f}")
            return completed

        stage_dir = self._stage_dir(phase, engine, selection.name)
        stage_dir.mkdir(parents=True, exist_ok=True)
        ledger = self._ledger(phase, engine, selection.name)
        print(
            f"STAGE_START {phase} {engine} {selection.name} "
            f"tokens={ledger.used_tokens}/{self.config.budget.per_engine_stage_tokens} "
            f"usd={ledger.used_cost_usd}/{self.config.budget.per_engine_stage_usd}",
            flush=True,
        )
        evaluator = RadiologyRougeEvaluator(
            selection=selection,
            openrouter_client=self.report_client,
            ledger=ledger,
            report_max_tokens=self.config.model.report_max_tokens,
            max_example_evals=self.config.budget.max_evals if engine != "gepa" else None,
            log_path=stage_dir / "evaluation_examples.jsonl",
        )
        # background is deliberately empty for every engine. Unlike objective,
        # it is optional everywhere it is consumed: AutoResearchEngine.run and
        # MetaHarnessEngine.run default it to "" and substitute a placeholder
        # line rather than raising, and upstream gepa.optimize_anything
        # defaults it to None and coerces that to "". It is also never merged
        # into seed_candidate or any candidate text that gets scored -- it is
        # extra task framing shown only to the optimizer's own reasoning, not
        # part of the prompt being compared. Leaving it empty means every
        # engine's only inputs are the seed prompt and the one-line objective.
        background = ""
        if engine == "gepa":
            result = run_gepa(
                workspace_root=self.workspace_root,
                seed_candidate=seed_candidate,
                evaluator=evaluator,
                client=self.client,
                ledger=ledger,
                objective=OBJECTIVE,
                background=background,
                run_dir=stage_dir / "engine_state",
                output_dir=stage_dir / "upstream_output",
                max_evals=self.config.budget.max_evals,
                proposer_max_tokens=self.config.model.proposer_max_tokens,
                seed=self.config.random_seed,
            )
        else:
            engine_class = AutoResearchEngine if engine == "autoresearch" else MetaHarnessEngine
            optimizer = engine_class(
                client=self.client,
                evaluator=evaluator,
                ledger=ledger,
                workdir=stage_dir / "engine_state",
                # Native engine checkpoints store example-level evaluation
                # units, matching upstream's max_evals contract exactly.
                max_evals=self.config.budget.max_evals,
                # The previous native default of 100 iterations could end a
                # stage before the 850k floor.  Match the deliberately
                # non-binding evaluation ceiling; the ledger remains the hard
                # token/USD stop, so this cannot increase maximum spend.
                max_iterations=self.config.budget.max_evals,
                max_output_tokens=self.config.model.proposer_max_tokens,
                resume=self.resume and (stage_dir / "engine_state").exists(),
            )
            result = optimizer.run(seed_candidate, objective=OBJECTIVE, background=background)

        ledger_payload = ledger.snapshot()
        validated_tokens, validated_cost = _assert_stage_ledger_within_caps(
            ledger_payload,
            label=self._stage_key(phase, engine, selection.name),
            minimum_tokens=0,
        )
        within_required_token_band = (
            self.config.budget.minimum_stage_tokens
            <= validated_tokens
            <= self.config.budget.per_engine_stage_tokens
        )
        stage_audit = {
            "schema_version": 1,
            "phase": phase,
            "engine": engine,
            "selection": selection.name,
            "used_or_conservatively_reserved_tokens": validated_tokens,
            "minimum_stage_tokens": self.config.budget.minimum_stage_tokens,
            "token_cap": self.config.budget.per_engine_stage_tokens,
            "used_or_conservatively_reserved_usd": str(validated_cost),
            "usd_cap": str(self.config.budget.per_engine_stage_usd),
            "within_budget": True,
            "within_required_token_band": within_required_token_band,
            "audited_at": _utc_now(),
        }
        atomic_write_json(stage_dir / "stage_audit.json", stage_audit)
        if not within_required_token_band:
            raise RuntimeError(
                "stage ledger is below minimum token utilization: "
                f"{self._stage_key(phase, engine, selection.name)}: "
                f"{validated_tokens}/{self.config.budget.minimum_stage_tokens} required tokens "
                f"({self.config.budget.per_engine_stage_tokens} hard maximum)"
            )
        payload = {
            "schema_version": 1,
            "input_schema_version": INPUT_SCHEMA_VERSION,
            "phase": phase,
            "engine": engine,
            "selection": selection.name,
            "seed_candidate_sha256": seed_digest,
            "best_candidate": result.best_candidate,
            "best_score": result.best_score,
            "metadata": _json_safe(result.metadata),
            "evaluator_example_calls": evaluator.example_evals,
            "ledger": ledger_payload,
            "stage_audit": stage_audit,
            "completed_at": _utc_now(),
        }
        atomic_write_json(stage_dir / "result.json", payload)
        self.store.mark_complete(
            self._stage_key(phase, engine, selection.name),
            {
                "best_score": result.best_score,
                "used_tokens": validated_tokens,
                "minimum_stage_tokens": self.config.budget.minimum_stage_tokens,
                "token_limit": self.config.budget.per_engine_stage_tokens,
                "completion_guard_version": COMPLETION_GUARD_VERSION,
                "seed_candidate_sha256": seed_digest,
            },
        )
        print(
            f"STAGE_COMPLETE {phase} {engine} {selection.name} "
            f"score={result.best_score:.6f} tokens={validated_tokens} "
            f"usd={ledger.used_cost_usd}"
        )
        return result

    def _run_phase1(self, selection: Selection) -> dict[str, EngineResult]:
        if not self.phase1_parallel:
            return {
                engine: self._run_stage(
                    phase="phase1", engine=engine, selection=selection, seed_candidate=SEED_PROMPT
                )
                for engine in ENGINE_ORDER
            }
        results: dict[str, EngineResult] = {}
        with ThreadPoolExecutor(max_workers=len(ENGINE_ORDER), thread_name_prefix="omni-phase1") as pool:
            futures = {
                pool.submit(
                    self._run_stage,
                    phase="phase1",
                    engine=engine,
                    selection=selection,
                    seed_candidate=SEED_PROMPT,
                ): engine
                for engine in ENGINE_ORDER
            }
            for future in as_completed(futures):
                engine = futures[future]
                results[engine] = future.result()
        return {engine: results[engine] for engine in ENGINE_ORDER}

    def _write_phase1_candidates(
        self,
        selection: Selection,
        phase1: Mapping[str, EngineResult],
    ) -> dict[str, Any]:
        """Export every optimizer's candidate; do not select with in-loop scores."""

        missing = [engine for engine in ENGINE_ORDER if engine not in phase1]
        if missing:
            raise ValueError(f"cannot export Phase-1 candidates; missing engines: {missing}")
        target = self.output_root / "phase1_candidates" / selection.name
        target.mkdir(parents=True, exist_ok=True)
        candidates: dict[str, Any] = {}
        for engine in ENGINE_ORDER:
            result = phase1[engine]
            candidate = _canonical_candidate(result.best_candidate)
            prompt_path = target / f"optimized_{engine}_prompt_{selection.name}.txt"
            prompt_path.write_text(candidate + "\n", encoding="utf-8")
            candidates[engine] = {
                "candidate_sha256": _candidate_sha256(candidate),
                "optimization_score": float(result.best_score),
                "optimization_metric": "mean_rouge_l_f1",
                "prompt_path": prompt_path.relative_to(self.output_root).as_posix(),
                "stage_result_path": (
                    self._stage_dir("phase1", engine, selection.name) / "result.json"
                ).relative_to(self.output_root).as_posix(),
            }
        registry = {
            "schema_version": 2,
            "input_schema_version": INPUT_SCHEMA_VERSION,
            "selection": selection.name,
            "phase1_composition": "optimize_parallel",
            "optimization_metric": "mean_rouge_l_f1",
            "selection_status": "pending_matched_composite_rerank",
            "selection_metric": "mean_i((GREEN_i + ROUGE_L_F1_i) / 2)",
            "candidates": candidates,
            "exported_at": _utc_now(),
        }
        atomic_write_json(target / "candidate_registry.json", registry)
        return registry

    def _require_phase1(
        self,
        selection: Selection,
    ) -> tuple[dict[str, EngineResult], str, EngineResult, dict[str, Any]]:
        """Load Phase 1 and verify the later matched composite decision."""

        seed_digest = hashlib.sha256(SEED_PROMPT.encode("utf-8")).hexdigest()
        phase1: dict[str, EngineResult] = {}
        for engine in ENGINE_ORDER:
            result = self._read_completed_stage(
                "phase1",
                engine,
                selection.name,
                seed_candidate_sha256=seed_digest,
                required=True,
            )
            assert result is not None
            phase1[engine] = result

        registry_path = (
            self.output_root / "phase1_candidates" / selection.name / "candidate_registry.json"
        )
        if not registry_path.is_file():
            raise RuntimeError(f"Phase 2 requires the Phase-1 candidate registry: {registry_path}")
        registry = read_json(registry_path)
        expected_digests = {
            engine: _candidate_sha256(phase1[engine].best_candidate) for engine in ENGINE_ORDER
        }
        if registry.get("selection") != selection.name:
            raise RuntimeError(f"Phase-1 candidate registry selection mismatch: {registry_path}")
        registered = registry.get("candidates")
        if not isinstance(registered, Mapping):
            raise RuntimeError(f"Phase-1 candidate registry is malformed: {registry_path}")
        for engine in ENGINE_ORDER:
            row = registered.get(engine)
            if not isinstance(row, Mapping):
                raise RuntimeError(f"Phase-1 registry is missing {engine}: {registry_path}")
            if row.get("candidate_sha256") != expected_digests[engine]:
                raise RuntimeError(
                    f"Phase-1 candidate digest mismatch for {selection.name}/{engine}"
                )

        decision_path = self.output_root / "composite_decisions" / f"{selection.name}.json"
        if not decision_path.is_file():
            raise RuntimeError(
                "Phase 2 requires the Colab GREEN/ROUGE re-ranking decision: "
                f"{decision_path}"
            )
        decision = read_json(decision_path)
        if decision.get("status") != "complete" or decision.get("selection") != selection.name:
            raise RuntimeError(f"composite decision is incomplete or mismatched: {decision_path}")
        if decision.get("metric_name") != "mean_green_rouge_l_f1":
            raise RuntimeError(f"composite decision metric mismatch: {decision_path}")
        if decision.get("equation") != "argmax_engine(mean_i((GREEN_i + ROUGE_L_F1_i) / 2))":
            raise RuntimeError(f"composite decision equation mismatch: {decision_path}")
        if decision.get("candidate_sha256s") != expected_digests:
            raise RuntimeError(f"composite decision candidate digests mismatch: {decision_path}")
        raw_scores = decision.get("scores")
        if not isinstance(raw_scores, Mapping) or set(raw_scores) != set(ENGINE_ORDER):
            raise RuntimeError(f"composite decision must score all three engines: {decision_path}")
        composite_scores: dict[str, float] = {}
        for engine in ENGINE_ORDER:
            row = raw_scores[engine]
            if not isinstance(row, Mapping):
                raise RuntimeError(f"malformed composite score for {engine}: {decision_path}")
            score = float(row["mean_composite"])
            if not math.isfinite(score):
                raise RuntimeError(f"non-finite composite score for {engine}: {decision_path}")
            composite_scores[engine] = score
        winner_engine = max(ENGINE_ORDER, key=lambda engine: composite_scores[engine])
        winner_result = phase1[winner_engine]
        if decision.get("winner") != winner_engine:
            raise RuntimeError(
                f"composite decision winner mismatch for {selection.name}: "
                f"stored={decision.get('winner')!r}, recomputed={winner_engine!r}"
            )
        if decision.get("winner_candidate_sha256") != expected_digests[winner_engine]:
            raise RuntimeError(f"composite winner prompt digest mismatch: {decision_path}")
        return phase1, winner_engine, winner_result, decision

    def _export_final(
        self,
        selection: Selection,
        engine: str,
        result: EngineResult,
        phase1: Mapping[str, EngineResult],
        decision: Mapping[str, Any],
    ) -> None:
        # Preserve the existing downstream scoring-pipeline discovery contract.
        # The manifest/audit explicitly state that 4M is a maximum, not padding.
        target = self.output_root / "omni_4m_outputs" / selection.name
        target.mkdir(parents=True, exist_ok=True)
        prompt_path = target / f"optimized_omni_prompt_{selection.name}.txt"
        prompt_path.write_text(result.best_candidate.strip() + "\n", encoding="utf-8")
        program = {
            "generate": {
                "signature": {
                    "instructions": result.best_candidate,
                    "fields": [
                        {"prefix": "Keywords:", "description": "${keywords}", "__dspy_field_type": "input"},
                        {"prefix": "Report:", "description": "The final radiology report only.", "__dspy_field_type": "output"},
                    ],
                }
            }
        }
        atomic_write_json(target / f"optimized_omni_program_{selection.name}.json", program)
        atomic_write_json(
            target / "omni_result.json",
            {
                "input_schema_version": INPUT_SCHEMA_VERSION,
                "selection": selection.name,
                "winner_equation": "argmax_engine(mean_i((GREEN_i + ROUGE_L_F1_i) / 2))",
                "phase1_optimization_metric": "mean_rouge_l_f1",
                "phase1_optimization_scores": {
                    name: value.best_score for name, value in phase1.items()
                },
                "composite_selection_scores": decision["scores"],
                "composite_selection_winner": engine,
                "phase2_engine": engine,
                "phase2_seed_is_composite_winner": True,
                "phase2_optimization_metric": "mean_rouge_l_f1",
                "final_optimization_score": result.best_score,
                "method": "omni_parallel_rouge_then_composite_vote_continue",
            },
        )

    def _audit_phase1(
        self,
        selections: Iterable[str],
        *,
        destination: str | Path | None = None,
    ) -> dict[str, Any]:
        """Audit the three configured Phase-1 stage ledgers per selection."""

        names = tuple(selections)
        expected_paths = {
            f"stages/phase1/{engine}/{name}/ledger.json"
            for name in names
            for engine in ENGINE_ORDER
        }
        ledgers: list[dict[str, Any]] = []
        stage_spend: list[tuple[int, Decimal]] = []
        for path in sorted(
            (self.output_root / "stages" / "phase1").glob("*/*/ledger.json")
        ):
            if path.parent.name not in names:
                continue
            relative = path.relative_to(self.output_root).as_posix()
            if relative not in expected_paths:
                raise RuntimeError(f"unexpected Phase-1 ledger: {relative}")
            payload = read_json(path)
            if int(payload.get("token_limit", -1)) != self.config.budget.per_engine_stage_tokens:
                raise RuntimeError(f"Phase-1 token limit mismatch: {relative}")
            if Decimal(str(payload.get("cost_limit_usd", "-1"))) != Decimal(
                str(self.config.budget.per_engine_stage_usd)
            ):
                raise RuntimeError(f"Phase-1 USD limit mismatch: {relative}")
            stage_spend.append(
                _assert_stage_ledger_within_caps(
                    payload,
                    label=relative,
                    minimum_tokens=self.config.budget.minimum_stage_tokens,
                )
            )
            ledgers.append({"path": relative, **payload})

        found_paths = {str(item["path"]) for item in ledgers}
        if found_paths != expected_paths:
            raise RuntimeError(
                "Phase-1 audit is missing expected ledgers: "
                f"{sorted(expected_paths - found_paths)}"
            )
        incomplete = [
            self._stage_key("phase1", engine, name)
            for name in names
            for engine in ENGINE_ORDER
            if not self.store.is_complete(self._stage_key("phase1", engine, name))
        ]
        if incomplete:
            raise RuntimeError(f"Phase-1 audit found incomplete stages: {incomplete}")

        total_tokens = sum(tokens for tokens, _ in stage_spend)
        total_usd = sum((usd for _, usd in stage_spend), Decimal(0))
        minimum_total_tokens = (
            len(names)
            * len(ENGINE_ORDER)
            * self.config.budget.minimum_stage_tokens
        )
        token_cap = (
            len(names)
            * len(ENGINE_ORDER)
            * self.config.budget.per_engine_stage_tokens
        )
        usd_cap = (
            Decimal(len(names))
            * Decimal(len(ENGINE_ORDER))
            * Decimal(str(self.config.budget.per_engine_stage_usd))
        )
        if total_tokens < minimum_total_tokens or total_tokens > token_cap or total_usd > usd_cap:
            raise RuntimeError(
                f"Phase-1 utilization audit failed: "
                f"{minimum_total_tokens}<={total_tokens}<={token_cap} tokens, "
                f"${total_usd}/${usd_cap}"
            )
        stage_token_usage = [
            {
                "path": str(ledger["path"]),
                "used_or_conservatively_reserved_tokens": tokens,
                "minimum_stage_tokens": self.config.budget.minimum_stage_tokens,
                "token_cap": self.config.budget.per_engine_stage_tokens,
                "within_required_token_band": True,
            }
            for ledger, (tokens, _cost) in zip(ledgers, stage_spend, strict=True)
        ]
        audit = {
            "phase": "phase1",
            "selections": list(names),
            "stage_ledgers": len(ledgers),
            "expected_stage_ledgers": len(names) * len(ENGINE_ORDER),
            "used_or_conservatively_reserved_tokens": total_tokens,
            "minimum_required_tokens": minimum_total_tokens,
            "minimum_stage_tokens": self.config.budget.minimum_stage_tokens,
            "token_cap": token_cap,
            "used_or_conservatively_reserved_usd": str(total_usd),
            "usd_cap": str(usd_cap),
            "campaign_token_cap": self.config.budget.campaign_tokens,
            "campaign_usd_cap": str(self.config.budget.campaign_usd),
            "within_budget": True,
            "within_required_token_band": True,
            "stage_token_usage": stage_token_usage,
            "budget_semantics": (
                "Each selection has three independent Phase-1 stages; every completed "
                f"stage must use {self.config.budget.minimum_stage_tokens}-"
                f"{self.config.budget.per_engine_stage_tokens} total OpenRouter tokens and "
                f"remain at or below ${self.config.budget.per_engine_stage_usd}"
            ),
            "audited_at": _utc_now(),
        }
        audit_path = (
            Path(destination)
            if destination is not None
            else self.output_root / "phase1_budget_audit.json"
        )
        atomic_write_json(audit_path, audit)
        return audit

    def _audit(
        self,
        selections: Iterable[str],
        *,
        destination: str | Path | None = None,
    ) -> dict[str, Any]:
        names = tuple(selections)
        expected_paths: set[str] = set()
        expected_stage_keys: list[str] = []
        for name in names:
            for engine in ENGINE_ORDER:
                expected_paths.add(f"stages/phase1/{engine}/{name}/ledger.json")
                expected_stage_keys.append(self._stage_key("phase1", engine, name))
            decision = read_json(self.output_root / "composite_decisions" / f"{name}.json")
            winner = str(decision["winner"])
            if winner not in ENGINE_ORDER:
                raise RuntimeError(f"invalid composite winner in decision for {name}: {winner}")
            expected_paths.add(f"stages/phase2/{winner}/{name}/ledger.json")
            expected_stage_keys.append(self._stage_key("phase2", winner, name))

        ledgers: list[dict[str, Any]] = []
        stage_spend: list[tuple[int, Decimal]] = []
        for phase_dir in sorted(
            (self.output_root / "stages").glob("*/*/*/ledger.json")
        ):
            relative = phase_dir.relative_to(self.output_root).as_posix()
            if phase_dir.parent.name not in names:
                continue
            if relative not in expected_paths:
                raise RuntimeError(
                    f"unexpected stage ledger for a requested selection: {relative}"
                )
            payload = read_json(phase_dir)
            if int(payload.get("token_limit", -1)) != self.config.budget.per_engine_stage_tokens:
                raise RuntimeError(f"stage token limit mismatch: {relative}")
            if Decimal(str(payload.get("cost_limit_usd", "-1"))) != Decimal(
                str(self.config.budget.per_engine_stage_usd)
            ):
                raise RuntimeError(f"stage USD limit mismatch: {relative}")
            stage_spend.append(
                _assert_stage_ledger_within_caps(
                    payload,
                    label=relative,
                    minimum_tokens=self.config.budget.minimum_stage_tokens,
                )
            )
            ledgers.append({"path": relative, **payload})
        found_paths = {str(item["path"]) for item in ledgers}
        if found_paths != expected_paths:
            missing = sorted(expected_paths - found_paths)
            raise RuntimeError(f"budget audit is missing expected stage ledgers: {missing}")
        incomplete = [key for key in expected_stage_keys if not self.store.is_complete(key)]
        if incomplete:
            raise RuntimeError(f"budget audit found incomplete stages: {incomplete}")
        total_tokens = sum(tokens for tokens, _ in stage_spend)
        total_usd = sum((usd for _, usd in stage_spend), Decimal(0))
        token_cap, usd_cap = self.config.budget.total_for(len(names))
        minimum_total_tokens = (
            len(names)
            * (len(ENGINE_ORDER) + 1)
            * self.config.budget.minimum_stage_tokens
        )
        if total_tokens < minimum_total_tokens or total_tokens > token_cap or total_usd > usd_cap:
            raise RuntimeError(
                f"Utilization audit failed: {minimum_total_tokens}<={total_tokens}<={token_cap} "
                f"tokens, ${total_usd}/${usd_cap}"
            )
        stage_token_usage = [
            {
                "path": str(ledger["path"]),
                "used_or_conservatively_reserved_tokens": tokens,
                "minimum_stage_tokens": self.config.budget.minimum_stage_tokens,
                "token_cap": self.config.budget.per_engine_stage_tokens,
                "within_required_token_band": True,
            }
            for ledger, (tokens, _cost) in zip(ledgers, stage_spend, strict=True)
        ]
        audit = {
            "method": "omni_parallel_rouge_then_composite_vote_continue",
            "optimization_metric": "mean_i(ROUGE_L_F1_i)",
            "selection_metric": "mean_i((GREEN_i + ROUGE_L_F1_i) / 2)",
            "selections": list(names),
            "stage_ledgers": len(ledgers),
            "expected_stage_ledgers": len(names) * (len(ENGINE_ORDER) + 1),
            "topology_complete": True,
            "used_or_conservatively_reserved_tokens": total_tokens,
            "minimum_required_tokens": minimum_total_tokens,
            "minimum_stage_tokens": self.config.budget.minimum_stage_tokens,
            "token_cap": token_cap,
            "used_or_conservatively_reserved_usd": str(total_usd),
            "usd_cap": str(usd_cap),
            "campaign_token_cap": self.config.budget.campaign_tokens,
            "campaign_usd_cap": str(self.config.budget.campaign_usd),
            "within_budget": True,
            "within_required_token_band": True,
            "stage_token_usage": stage_token_usage,
            "token_utilization": total_tokens / token_cap if token_cap else 0.0,
            "usd_utilization": float(total_usd / usd_cap) if usd_cap else 0.0,
            "budget_semantics": (
                f"Every completed stage must use {self.config.budget.minimum_stage_tokens}-"
                f"{self.config.budget.per_engine_stage_tokens} total OpenRouter tokens; "
                f"{self.config.budget.per_selection_tokens} tokens / "
                f"${self.config.budget.per_selection_usd} is the proportional maximum for "
                f"each selection, and {self.config.budget.campaign_tokens} tokens / "
                f"${self.config.budget.campaign_usd} is the hard maximum across all configured "
                "selections"
            ),
            "audited_at": _utc_now(),
        }
        audit_path = Path(destination) if destination is not None else self.output_root / "budget_audit.json"
        atomic_write_json(audit_path, audit)
        return audit

    def _prepare_run(
        self,
        selections: Iterable[str] | None,
        *,
        allow_create_manifest: bool,
    ) -> tuple[tuple[str, ...], dict[str, Selection]]:
        """Validate paid-model access and the immutable cross-machine run identity."""

        selected_names = tuple(selections or self.config.selections)
        if not selected_names or len(set(selected_names)) != len(selected_names):
            raise ValueError("requested selections must be non-empty and unique")
        unknown = sorted(set(selected_names) - set(self.config.selections))
        if unknown:
            raise ValueError(f"unknown selections: {unknown}")
        all_data = load_training_selections(self.dataset_root)

        if not os.environ.get("OPENROUTER_API_KEY") and getattr(self.client, "_api_key", None) is None:
            raise RuntimeError("OPENROUTER_API_KEY is not set")

        # Avoid the legacy root gepa.py import race before parallel Phase 1.
        import_official_gepa(self.workspace_root)
        provider_preflight = self.client.preflight()
        manifest_path = self.output_root / "run_manifest.json"
        identity = _identity_payload(self.workspace_root, self.dataset_root, self.config)
        identity_sha256 = _identity_digest(identity)
        if manifest_path.exists():
            previous = read_json(manifest_path)
            if previous.get("identity_sha256") != identity_sha256:
                raise RuntimeError(
                    "Run identity mismatch: configuration, training data, or implementation code "
                    "changed. Use a new RUN_ID instead of mixing checkpoints."
                )
            if previous.get("initial_requested_selections") != list(selected_names):
                raise RuntimeError(
                    "Requested selections differ from this run's original selection set. "
                    "Resume with the same selections or use a new RUN_ID."
                )
        else:
            if not allow_create_manifest:
                raise RuntimeError(
                    "Phase 2 requires the Phase-1 run_manifest.json and completed artifacts. "
                    "Run the phase1 command first and transfer the entire output directory."
                )
            unexpected = [path.name for path in self.output_root.iterdir() if path.name != "run_manifest.json"]
            if unexpected:
                raise RuntimeError(
                    "Output directory contains state but no validated run manifest; use a new RUN_ID: "
                    + ", ".join(sorted(unexpected))
                )
            atomic_write_json(
                manifest_path,
                {
                    "schema_version": 1,
                    "input_schema_version": INPUT_SCHEMA_VERSION,
                    "started_at": _utc_now(),
                    "method": "omni_parallel_rouge_then_composite_vote_continue",
                    "method_note": (
                        "Phase 1 matches optimize_parallel over GEPA, AutoResearch, and Meta-Harness "
                        "with the legacy stemmed ROUGE-L evaluator. It exports all three candidates. "
                        "A later matched GREEN/ROUGE re-score (optimize_vote semantics) selects the "
                        "candidate that seeds a fresh instance of its winning engine in Phase 2."
                    ),
                    "phase1_optimization_metric": "mean_i(ROUGE_L_F1_i)",
                    "winner_equation_after_phase1": (
                        "argmax_engine(mean_i((GREEN_i + ROUGE_L_F1_i) / 2))"
                    ),
                    "tie_order": list(ENGINE_ORDER),
                    "config": self.config.to_dict(),
                    "initial_requested_selections": list(selected_names),
                    "gepa_commit": PINNED_GEPA_COMMIT,
                    "legacy_metric_provenance": identity["legacy_metric_provenance"],
                    "identity": identity,
                    "identity_sha256": identity_sha256,
                    "provider_preflight": provider_preflight,
                    "secrets_serialized": False,
                },
            )
        return selected_names, all_data

    def _execute_phase1(
        self,
        selected_names: tuple[str, ...],
        all_data: Mapping[str, Selection],
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {"phase": "phase1", "selections": {}}
        for name in selected_names:
            selection = all_data[name]
            print(f"\nOMNI_PHASE1_SELECTION_START {name}")
            phase1 = self._run_phase1(selection)
            registry = self._write_phase1_candidates(selection, phase1)
            print(f"PHASE1_CANDIDATES_READY {name} engines={','.join(ENGINE_ORDER)}")
            selection_audit = self._audit_phase1(
                (name,),
                destination=self.output_root / "phase1_audits" / f"{name}.json",
            )
            summary["selections"][name] = {
                "candidate_registry": registry,
                "selection_status": "pending_matched_composite_rerank",
                "budget": selection_audit,
            }
        summary["budget"] = self._audit_phase1(selected_names)
        summary["completed_at"] = _utc_now()
        atomic_write_json(self.output_root / "phase1_summary.json", summary)
        return summary

    def _execute_phase2(
        self,
        selected_names: tuple[str, ...],
        all_data: Mapping[str, Selection],
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {"phase": "complete", "selections": {}}
        # Fail before any new paid call if the cross-machine transfer omitted
        # a ledger, result, or completion marker from any Phase-1 engine.
        summary["phase1_budget"] = self._audit_phase1(selected_names)
        for name in selected_names:
            selection = all_data[name]
            print(f"\nOMNI_PHASE2_SELECTION_START {name}")
            phase1, winner_engine, winner_result, decision = self._require_phase1(selection)
            print(
                f"PHASE2_SEED {name} engine={winner_engine} "
                f"composite_score={float(decision['scores'][winner_engine]['mean_composite']):.6f}"
            )
            final = self._run_stage(
                phase="phase2",
                engine=winner_engine,
                selection=selection,
                seed_candidate=winner_result.best_candidate,
            )
            self._export_final(selection, winner_engine, final, phase1, decision)
            selection_audit = self._audit(
                (name,),
                destination=self.output_root / "audits" / f"{name}.json",
            )
            summary["selections"][name] = {
                "phase1": decision,
                "final_engine": winner_engine,
                "final_score": final.best_score,
                "budget": selection_audit,
            }

        summary["budget"] = self._audit(selected_names)
        summary["completed_at"] = _utc_now()
        atomic_write_json(self.output_root / "run_summary.json", summary)
        return summary

    def run_phase1(self, *, selections: Iterable[str] | None = None) -> dict[str, Any]:
        """Run all three ROUGE-guided engines and persist every candidate."""

        selected_names, all_data = self._prepare_run(
            selections,
            allow_create_manifest=True,
        )
        return self._execute_phase1(selected_names, all_data)

    def run_phase2(self, *, selections: Iterable[str] | None = None) -> dict[str, Any]:
        """Continue only from a verified post-Phase-1 composite decision."""

        selected_names, all_data = self._prepare_run(
            selections,
            allow_create_manifest=False,
        )
        return self._execute_phase2(selected_names, all_data)

    def run(self, *, selections: Iterable[str] | None = None) -> dict[str, Any]:
        """Refuse to skip the required GPU composite re-ranking boundary."""

        del selections
        raise RuntimeError(
            "The complete workflow cannot run in one command: run `phase1`, perform the matched "
            "GREEN/ROUGE Colab re-ranking, copy composite_decisions into the output root, then "
            "run `phase2`."
        )


def plan_payload(
    *,
    workspace_root: str | Path,
    dataset_root: str | Path,
    selections: Iterable[str] | None = None,
    config: PipelineConfig | None = None,
) -> dict[str, Any]:
    """Validate data and return the exact no-network execution plan."""

    active = config or PipelineConfig()
    requested = tuple(selections or active.selections)
    data = load_training_selections(dataset_root)
    unknown = sorted(set(requested) - set(data))
    if unknown:
        raise ValueError(f"unknown selections: {unknown}")
    return {
        "method": "omni_parallel_rouge_then_composite_vote_continue",
        "phase1": list(ENGINE_ORDER),
        "phase1_composition": "optimize_parallel",
        "budget_scope": "four_million_tokens_across_the_complete_configured_campaign",
        "configured_selection_count": len(active.selections),
        "phase1_optimization_metric": "mean_i(ROUGE_L_F1_i)",
        "after_phase1": "matched GREEN/ROUGE re-score of all three saved candidates in Colab",
        "phase2": "fresh instance of the per-selection composite re-score winner",
        "winner_equation_after_phase1": (
            "argmax_engine(mean_i((GREEN_i + ROUGE_L_F1_i) / 2))"
        ),
        "green_required_during_phase1": False,
        "selections": {name: len(data[name].examples) for name in requested},
        "tokens_per_engine_stage_per_selection": active.budget.per_engine_stage_tokens,
        "minimum_stage_tokens": active.budget.minimum_stage_tokens,
        "completed_stage_token_range": [
            active.budget.minimum_stage_tokens,
            active.budget.per_engine_stage_tokens,
        ],
        "usd_per_engine_stage_per_selection": active.budget.per_engine_stage_usd,
        "tokens_per_selection": active.budget.per_selection_tokens,
        "usd_per_selection": active.budget.per_selection_usd,
        "campaign_token_cap": active.budget.campaign_tokens,
        "campaign_usd_cap": active.budget.campaign_usd,
        "max_example_evals_per_selection_stage": active.budget.max_evals,
        "max_optimizer_iterations_for_native_engines": active.budget.max_evals,
        "max_full_candidate_evals_for_native_engines": {
            name: active.budget.max_evals // len(data[name].examples) for name in requested
        },
        "maximum_tokens_for_requested_selections": active.budget.total_for(len(requested))[0],
        "maximum_usd_for_requested_selections": float(
            active.budget.total_for(len(requested))[1]
        ),
        "model": active.model.model,
        "temperature": active.model.temperature,
        "top_p": active.model.top_p,
        "optimizer_reasoning_effort": active.model.reasoning_effort,
        "report_reasoning_effort": active.model.report_reasoning_effort,
        "report_max_tokens": active.model.report_max_tokens,
        "optimizer_max_tokens": active.model.proposer_max_tokens,
        "test_data_read": False,
        "legacy_metric_provenance": {
            "repository": "CRASH-Lab/prompt-optimisers",
            "commit": LEGACY_PROMPT_OPTIMISERS_COMMIT,
            "path": "gepa.py",
            "blob_sha": LEGACY_GEPA_BLOB_SHA,
        },
        "workspace_root": str(Path(workspace_root).resolve()),
    }


__all__ = [
    "ENGINE_ORDER",
    "LEGACY_GEPA_BLOB_SHA",
    "LEGACY_PROMPT_OPTIMISERS_COMMIT",
    "OmniRunner",
    "SEED_PROMPT",
    "SnapshottingStageLedger",
    "choose_winner",
    "plan_payload",
]
