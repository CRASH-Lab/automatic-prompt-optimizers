#!/usr/bin/env python3
"""Fresh matched GREEN/ROUGE reranking for saved Omni Phase-1 prompts.

This file intentionally lives outside ``radiology_omni``.  The completed
Phase-1 manifests fingerprint every package source file, so adding the Colab
handoff utility to the package would invalidate those immutable run identities.

For each of the eight independent radiology selections the utility:

1. validates the three exported Phase-1 prompts and their SHA-256 digests;
2. generates one fresh report per prompt and training example with the exact
   registered report-model settings;
3. scores every report with GREEN and stemmed ROUGE-L F1;
4. selects ``argmax_engine(mean_i((GREEN_i + ROUGE_L_F1_i) / 2))``; and
5. writes the decision layout required by ``radiology_omni phase2``.

Generation and scoring are two separate durable checkpoints.  If GREEN fails
after a paid generation succeeded, rerunning this command reuses that report
instead of paying to generate it again.

As in upstream ``optimize_vote``, each candidate-level re-score is outside the
optimizer budgets. The fixed report calls are metered for disclosure and
resume auditing, but no separate token or USD limit is imposed on the vote.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path, PurePath
import re
import tempfile
import threading
import time
from typing import Any, Iterable, Mapping, Sequence
from uuid import uuid4
import zipfile
from urllib.parse import quote

from radiology_omni.budget import Reservation
from radiology_omni.checkpoint import atomic_write_json, read_json
from radiology_omni.config import PipelineConfig
from radiology_omni.data import EXPECTED_SELECTIONS, Example, Selection, load_training_selections
from radiology_omni.evaluator import RadiologyCompositeEvaluator, make_report_client
from radiology_omni.green import (
    GREEN_MODEL_NAME,
    GREEN_SERVICE_CONTRACT,
    GREEN_SOURCE_COMMIT,
    GREEN_URL_ENV,
    BatchGreenClient,
    GreenClient,
    resolve_green_url,
)
from radiology_omni.metrics import composite_score, rouge_l_f1
from radiology_omni.openrouter import (
    OpenRouterClient,
    OpenRouterResponseError,
    OpenRouterTransportError,
)
from radiology_omni.runner import ENGINE_ORDER


SCHEMA_VERSION = 1
METRIC_NAME = "mean_green_rouge_l_f1"
EQUATION = "argmax_engine(mean_i((GREEN_i + ROUGE_L_F1_i) / 2))"
PROTOCOL_NAME = "fresh_matched_optimize_vote"
USAGE_LEDGER_MODE = "usage_only_no_enforcement"
UPSTREAM_VOTE_BUDGET_SEMANTICS = "optimize_vote_rescore_outside_any_budget"
UPSTREAM_GEPA_OMNI_COMMIT = "e121bfd4762b9c8f32ba4ad12ec3183b79f4f8e1"
_SAFE_RECORD_ID = re.compile(r"^[A-Za-z0-9._-]+$")


class RerankError(RuntimeError):
    """Raised when a reranking input or checkpoint violates the protocol."""


class DurableUsageLedger:
    """Persist report-generation usage without imposing a token or USD cap.

    Upstream ``optimize_vote`` invokes the common evaluator outside every
    optimizer/evaluation budget.  The local OpenRouter client still requires
    reservation hooks for safe request accounting, so this adapter implements
    that interface while always returning the requested output allowance.  It
    records exact provider usage for successful responses and separately
    records a conservative upper bound for dispatched requests whose response
    was lost.  Neither value can stop or resize a request.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        *,
        snapshot_path: str | Path,
        name: str,
        input_usd_per_million: Decimal | float | str,
        output_usd_per_million: Decimal | float | str,
        jsonl_path: str | Path | None = None,
        read_only: bool = False,
    ) -> None:
        self.snapshot_path = Path(snapshot_path)
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self.name = name
        self.input_usd_per_million = Decimal(str(input_usd_per_million))
        self.output_usd_per_million = Decimal(str(output_usd_per_million))
        if self.input_usd_per_million < 0 or self.output_usd_per_million < 0:
            raise ValueError("prices cannot be negative")
        self._used_tokens = 0
        self._used_cost_usd = Decimal(0)
        self._completed_calls = 0
        self._rolled_back_calls = 0
        self._forfeited_calls = 0
        self._unknown_token_upper_bound = 0
        self._unknown_cost_upper_bound = Decimal(0)
        self._recovered_inflight_calls = 0
        self._reservations: dict[str, Reservation] = {}
        self._created_at = _utc_now()
        self._lock = threading.RLock()

        existing = read_json(self.snapshot_path, None)
        if existing is not None:
            self._restore(existing)
            stale = list(self._reservations.values())
            if stale:
                if read_only:
                    raise RerankError(
                        f"usage ledger has an unfinished request: {self.snapshot_path}"
                    )
                self._reservations.clear()
                self._forfeited_calls += len(stale)
                self._recovered_inflight_calls += len(stale)
                self._unknown_token_upper_bound += sum(item.reserved_tokens for item in stale)
                self._unknown_cost_upper_bound += sum(
                    (item.reserved_cost_usd for item in stale), Decimal(0)
                )
                for item in stale:
                    self._append_event(
                        "recovered_inflight_as_unknown",
                        reservation_id=item.id,
                        call_type=item.call_type,
                        reserved_tokens=item.reserved_tokens,
                        reserved_cost_usd=str(item.reserved_cost_usd),
                    )
            if not read_only:
                self._persist()
        else:
            if read_only:
                raise FileNotFoundError(self.snapshot_path)
            self._persist()

    @property
    def used_tokens(self) -> int:
        with self._lock:
            return self._used_tokens

    @property
    def used_cost_usd(self) -> Decimal:
        with self._lock:
            return self._used_cost_usd

    def affordable_output_tokens(self, input_token_upper_bound: int, requested: int) -> int:
        if input_token_upper_bound < 0 or requested <= 0:
            raise ValueError("input bound must be non-negative and requested output positive")
        return int(requested)

    def _estimate_cost(self, input_token_upper_bound: int, max_output_tokens: int) -> Decimal:
        return (
            Decimal(input_token_upper_bound) * self.input_usd_per_million
            + Decimal(max_output_tokens) * self.output_usd_per_million
        ) / Decimal(1_000_000)

    def reserve(
        self,
        *,
        input_token_upper_bound: int,
        max_output_tokens: int,
        call_type: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> Reservation:
        if input_token_upper_bound < 0 or max_output_tokens <= 0:
            raise ValueError("input bound must be non-negative and output limit positive")
        if not call_type.strip():
            raise ValueError("call_type must not be empty")
        reservation = Reservation(
            id=uuid4().hex,
            call_type=call_type,
            input_token_upper_bound=input_token_upper_bound,
            max_output_tokens=max_output_tokens,
            reserved_tokens=input_token_upper_bound + max_output_tokens,
            reserved_cost_usd=self._estimate_cost(input_token_upper_bound, max_output_tokens),
            metadata=dict(metadata or {}),
        )
        with self._lock:
            self._reservations[reservation.id] = reservation
            self._append_event("reserved", reservation=reservation.to_dict())
            self._persist()
        return reservation

    def commit(
        self,
        reservation: Reservation | str,
        usage: Any | None = None,
        *,
        total_tokens: int | None = None,
        cost_usd: Decimal | float | str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        cached_tokens: int | None = None,
        model: str | None = None,
        provider: str | None = None,
        response_id: str | None = None,
    ) -> dict[str, Any]:
        if usage is not None:
            getter = (
                usage.get
                if isinstance(usage, Mapping)
                else lambda key, default=None: getattr(usage, key, default)
            )
            total_tokens = getter("total_tokens", total_tokens)
            cost_usd = getter("cost", getter("cost_usd", cost_usd))
            prompt_tokens = getter("prompt_tokens", prompt_tokens)
            completion_tokens = getter("completion_tokens", completion_tokens)
            reasoning_tokens = getter("reasoning_tokens", reasoning_tokens)
            cached_tokens = getter("cached_tokens", cached_tokens)
        if total_tokens is None or cost_usd is None:
            raise ValueError("exact total_tokens and cost_usd are required")
        actual_tokens = int(total_tokens)
        actual_cost = Decimal(str(cost_usd))
        if actual_tokens < 0 or actual_cost < 0:
            raise ValueError("actual usage cannot be negative")
        reservation_id = reservation.id if isinstance(reservation, Reservation) else str(reservation)
        with self._lock:
            active = self._reservations.pop(reservation_id, None)
            if active is None:
                raise KeyError(f"unknown or finalized reservation: {reservation_id}")
            self._used_tokens += actual_tokens
            self._used_cost_usd += actual_cost
            self._completed_calls += 1
            record = {
                "reservation_id": active.id,
                "call_type": active.call_type,
                "metadata": dict(active.metadata),
                "prompt_tokens": int(prompt_tokens or 0),
                "completion_tokens": int(completion_tokens or 0),
                "reasoning_tokens": int(reasoning_tokens or 0),
                "cached_tokens": int(cached_tokens or 0),
                "total_tokens": actual_tokens,
                "cost_usd": str(actual_cost),
                "model": model,
                "provider": provider,
                "response_id": response_id,
                "over_reservation": (
                    actual_tokens > active.reserved_tokens
                    or actual_cost > active.reserved_cost_usd
                ),
            }
            self._append_event("committed", **record)
            self._persist()
            return record

    def rollback(self, reservation: Reservation | str, *, reason: str = "request_failed") -> None:
        reservation_id = reservation.id if isinstance(reservation, Reservation) else str(reservation)
        with self._lock:
            active = self._reservations.pop(reservation_id, None)
            if active is None:
                raise KeyError(f"unknown or finalized reservation: {reservation_id}")
            self._rolled_back_calls += 1
            self._append_event(
                "rolled_back",
                reservation_id=active.id,
                call_type=active.call_type,
                reason=reason,
            )
            self._persist()

    def forfeit(
        self,
        reservation: Reservation | str,
        *,
        reason: str = "response_usage_unknown",
    ) -> None:
        reservation_id = reservation.id if isinstance(reservation, Reservation) else str(reservation)
        with self._lock:
            active = self._reservations.pop(reservation_id, None)
            if active is None:
                raise KeyError(f"unknown or finalized reservation: {reservation_id}")
            self._forfeited_calls += 1
            self._unknown_token_upper_bound += active.reserved_tokens
            self._unknown_cost_upper_bound += active.reserved_cost_usd
            self._append_event(
                "forfeited_as_unknown",
                reservation_id=active.id,
                call_type=active.call_type,
                reserved_tokens=active.reserved_tokens,
                reserved_cost_usd=str(active.reserved_cost_usd),
                reason=reason,
            )
            self._persist()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema_version": self.SCHEMA_VERSION,
                "mode": USAGE_LEDGER_MODE,
                "budget_enforced": False,
                "upstream_budget_semantics": UPSTREAM_VOTE_BUDGET_SEMANTICS,
                "name": self.name,
                "input_usd_per_million": str(self.input_usd_per_million),
                "output_usd_per_million": str(self.output_usd_per_million),
                "used_tokens": self._used_tokens,
                "used_cost_usd": str(self._used_cost_usd),
                "completed_calls": self._completed_calls,
                "rolled_back_calls": self._rolled_back_calls,
                "forfeited_calls": self._forfeited_calls,
                "unknown_dispatch_token_upper_bound": self._unknown_token_upper_bound,
                "unknown_dispatch_cost_usd_upper_bound": str(self._unknown_cost_upper_bound),
                "recovered_inflight_calls": self._recovered_inflight_calls,
                "reservations": [item.to_dict() for item in self._reservations.values()],
                "created_at": self._created_at,
                "updated_at": _utc_now(),
            }

    def _restore(self, payload: Any) -> None:
        if not isinstance(payload, Mapping):
            raise RerankError(f"usage ledger must be a JSON object: {self.snapshot_path}")
        expected = {
            "schema_version": self.SCHEMA_VERSION,
            "mode": USAGE_LEDGER_MODE,
            "budget_enforced": False,
            "upstream_budget_semantics": UPSTREAM_VOTE_BUDGET_SEMANTICS,
            "name": self.name,
            "input_usd_per_million": str(self.input_usd_per_million),
            "output_usd_per_million": str(self.output_usd_per_million),
        }
        mismatch = {
            key: (payload.get(key), value)
            for key, value in expected.items()
            if payload.get(key) != value
        }
        if mismatch:
            raise RerankError(f"usage-ledger identity mismatch: {self.snapshot_path}: {mismatch}")
        self._used_tokens = int(payload.get("used_tokens", 0))
        self._used_cost_usd = Decimal(str(payload.get("used_cost_usd", "0")))
        self._completed_calls = int(payload.get("completed_calls", 0))
        self._rolled_back_calls = int(payload.get("rolled_back_calls", 0))
        self._forfeited_calls = int(payload.get("forfeited_calls", 0))
        self._unknown_token_upper_bound = int(
            payload.get("unknown_dispatch_token_upper_bound", 0)
        )
        self._unknown_cost_upper_bound = Decimal(
            str(payload.get("unknown_dispatch_cost_usd_upper_bound", "0"))
        )
        self._recovered_inflight_calls = int(payload.get("recovered_inflight_calls", 0))
        self._created_at = str(payload.get("created_at") or self._created_at)
        self._reservations = {
            item.id: item
            for item in (
                Reservation.from_dict(raw) for raw in (payload.get("reservations") or [])
            )
        }
        values = (
            self._used_tokens,
            self._used_cost_usd,
            self._completed_calls,
            self._rolled_back_calls,
            self._forfeited_calls,
            self._unknown_token_upper_bound,
            self._unknown_cost_upper_bound,
            self._recovered_inflight_calls,
        )
        if any(value < 0 for value in values):
            raise RerankError(f"usage ledger contains a negative counter: {self.snapshot_path}")

    def _append_event(self, status: str, **fields: Any) -> None:
        if self.jsonl_path is None:
            return
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        row = {"timestamp": _utc_now(), "ledger": self.name, "status": status, **fields}
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _persist(self) -> None:
        atomic_write_json(self.snapshot_path, self.snapshot())


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_text(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RerankError(f"{label} must be non-empty text")
    return value.strip()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unit_score(value: Any, *, label: str) -> float:
    if isinstance(value, bool):
        raise RerankError(f"{label} must be a real number")
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise RerankError(f"{label} must be a real number") from exc
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise RerankError(f"{label} must be finite and in [0, 1], got {score!r}")
    return score


def _safe_relative(root: Path, value: Any, *, label: str) -> Path:
    text = _canonical_text(value, label=label)
    pure = PurePath(text)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise RerankError(f"{label} is not a safe relative path: {text!r}")
    candidate = (root / Path(*pure.parts)).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise RerankError(f"{label} escapes its selection root: {text!r}") from exc
    return candidate


def _atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _load_config(path: Path) -> PipelineConfig:
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise RerankError(f"configuration must contain one JSON object: {path}")
    return PipelineConfig.from_dict(dict(payload))


def _dataset_hashes(dataset_root: Path) -> dict[str, str]:
    files = sorted(path for path in dataset_root.rglob("*_train.jsonl") if path.is_file())
    return {
        path.relative_to(dataset_root).as_posix(): _sha256_file(path)
        for path in files
    }


def preflight_with_registered_price_ceiling(client: OpenRouterClient) -> dict[str, Any]:
    """Validate the live route while treating registered prices as ceilings.

    Phase-1 manifests contain the prices that were live when optimization ran,
    so changing the immutable configuration would invalidate those manifests.
    OpenRouter endpoint discounts can nevertheless lower a provider's live
    price. A decrease is safe and is recorded alongside the immutable
    registered rate; an increase remains a hard preflight failure. Selection
    re-score usage itself is metered without a cap, matching ``optimize_vote``.
    """

    config = client.config
    model_path = quote(config.model, safe="/")
    endpoint_url = f"{config.base_url.rstrip('/')}/models/{model_path}/endpoints"
    raw = client._metadata_transport(  # noqa: SLF001 - reuse the audited transport once
        endpoint_url,
        min(config.request_timeout_seconds, 60.0),
    )
    data = raw.get("data") if isinstance(raw, Mapping) else None
    endpoints = data.get("endpoints") if isinstance(data, Mapping) else None
    matches = (
        [
            row
            for row in endpoints
            if isinstance(row, Mapping) and row.get("provider_name") == config.provider
        ]
        if isinstance(endpoints, list)
        else []
    )
    if len(matches) != 1 or not isinstance(matches[0].get("pricing"), Mapping):
        # Reuse the canonical client validation for a precise structural error.
        return OpenRouterClient(
            config,
            metadata_transport=lambda _url, _timeout: raw,
        ).preflight()

    pricing = matches[0]["pricing"]
    try:
        live_input_per_token = Decimal(str(pricing["prompt"]))
        live_output_per_token = Decimal(str(pricing["completion"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise OpenRouterResponseError(
            "The pinned endpoint has invalid pricing metadata"
        ) from exc
    if live_input_per_token < 0 or live_output_per_token < 0:
        raise OpenRouterResponseError("The pinned endpoint has negative pricing metadata")

    million = Decimal(1_000_000)
    live_input = live_input_per_token * million
    live_output = live_output_per_token * million
    registered_input = Decimal(str(config.input_usd_per_million))
    registered_output = Decimal(str(config.output_usd_per_million))

    # Validate every non-price route property through the canonical preflight,
    # using a temporary configuration that exactly reflects the fetched rates.
    live_config = replace(
        config,
        input_usd_per_million=float(live_input),
        output_usd_per_million=float(live_output),
    )
    validated = OpenRouterClient(
        live_config,
        metadata_transport=lambda _url, _timeout: raw,
    ).preflight()

    if live_input > registered_input or live_output > registered_output:
        raise OpenRouterResponseError(
            f"Live {config.provider} pricing exceeds the Phase-1 registered ceilings: "
            f"live input/output={live_input}/{live_output}, "
            f"registered={registered_input}/{registered_output} USD per million tokens"
        )

    return {
        **validated,
        "pricing_policy": "live_not_above_phase1_registered_ceiling",
        "registered_input_usd_per_million": str(registered_input),
        "registered_output_usd_per_million": str(registered_output),
        "live_input_usd_per_million": str(live_input),
        "live_output_usd_per_million": str(live_output),
    }


def _validate_phase1_audit(selection_root: Path, selection: str) -> Mapping[str, Any]:
    path = selection_root / "phase1_audits" / f"{selection}.json"
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise RerankError(f"malformed Phase-1 audit: {path}")
    required = {
        "phase": "phase1",
        "selections": [selection],
        "expected_stage_ledgers": 3,
        "stage_ledgers": 3,
        "within_budget": True,
        "within_required_token_band": True,
    }
    mismatched = {
        key: (payload.get(key), expected)
        for key, expected in required.items()
        if payload.get(key) != expected
    }
    rows = payload.get("stage_token_usage")
    if mismatched or not isinstance(rows, list) or len(rows) != len(ENGINE_ORDER):
        raise RerankError(f"Phase-1 audit is not a valid 3/3 completion: {path}: {mismatched}")
    if any(
        not isinstance(row, Mapping) or row.get("within_required_token_band") is not True
        for row in rows
    ):
        raise RerankError(f"Phase-1 audit contains an invalid stage: {path}")
    return payload


def _validate_manifest(
    selection_root: Path,
    selection: str,
    config: PipelineConfig,
    dataset_hashes: Mapping[str, str],
) -> Mapping[str, Any]:
    path = selection_root / "run_manifest.json"
    manifest = read_json(path)
    if not isinstance(manifest, Mapping):
        raise RerankError(f"malformed Phase-1 manifest: {path}")
    if manifest.get("method") != "omni_parallel_rouge_then_composite_vote_continue":
        raise RerankError(f"unexpected Phase-1 method: {path}")
    requested = manifest.get("initial_requested_selections")
    if requested != [selection]:
        raise RerankError(f"Phase-1 manifest selection mismatch: {path}: {requested!r}")
    if manifest.get("config") != config.to_dict():
        raise RerankError(f"Phase-1 manifest/config mismatch: {path}")
    identity = manifest.get("identity")
    if not isinstance(identity, Mapping) or identity.get("dataset_files") != dict(dataset_hashes):
        raise RerankError(f"Phase-1 manifest/dataset hash mismatch: {path}")
    return manifest


def load_phase1_candidates(
    *,
    phase1_base: Path,
    selection: str,
    config: PipelineConfig,
    dataset_hashes: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Validate and load the three immutable exported prompts."""

    selection_root = (phase1_base / selection).resolve()
    if not selection_root.is_dir():
        raise RerankError(f"missing Phase-1 selection root: {selection_root}")
    _validate_manifest(selection_root, selection, config, dataset_hashes)
    _validate_phase1_audit(selection_root, selection)

    registry_path = selection_root / "phase1_candidates" / selection / "candidate_registry.json"
    registry = read_json(registry_path)
    expected_registry = {
        "schema_version": 2,
        "selection": selection,
        "phase1_composition": "optimize_parallel",
        "optimization_metric": "mean_rouge_l_f1",
        "selection_status": "pending_matched_composite_rerank",
        "selection_metric": "mean_i((GREEN_i + ROUGE_L_F1_i) / 2)",
    }
    if not isinstance(registry, Mapping):
        raise RerankError(f"malformed candidate registry: {registry_path}")
    mismatched = {
        key: (registry.get(key), expected)
        for key, expected in expected_registry.items()
        if registry.get(key) != expected
    }
    raw_candidates = registry.get("candidates")
    if mismatched or not isinstance(raw_candidates, Mapping) or set(raw_candidates) != set(ENGINE_ORDER):
        raise RerankError(f"invalid candidate registry: {registry_path}: {mismatched}")

    prompts: dict[str, str] = {}
    digests: dict[str, str] = {}
    for engine in ENGINE_ORDER:
        row = raw_candidates.get(engine)
        if not isinstance(row, Mapping):
            raise RerankError(f"registry is missing {engine}: {registry_path}")
        prompt_path = _safe_relative(
            selection_root,
            row.get("prompt_path"),
            label=f"{selection}/{engine} prompt_path",
        )
        if not prompt_path.is_file():
            raise RerankError(f"missing exported prompt: {prompt_path}")
        prompt = _canonical_text(prompt_path.read_text(encoding="utf-8"), label=str(prompt_path))
        digest = _sha256_text(prompt)
        if digest != row.get("candidate_sha256"):
            raise RerankError(f"candidate SHA-256 mismatch: {selection}/{engine}")
        if row.get("optimization_metric") != "mean_rouge_l_f1":
            raise RerankError(f"candidate optimization metric mismatch: {selection}/{engine}")
        prompts[engine] = prompt
        digests[engine] = digest
    return prompts, digests


def build_plan(
    *,
    selections: Sequence[str],
    candidates: Mapping[str, Mapping[str, str]],
    config: PipelineConfig,
    max_workers: int,
) -> dict[str, Any]:
    candidate_count = len(selections) * len(ENGINE_ORDER)
    example_count = candidate_count * 20
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol": PROTOCOL_NAME,
        "upstream_gepa_omni_commit": UPSTREAM_GEPA_OMNI_COMMIT,
        "equation": EQUATION,
        "tie_order": list(ENGINE_ORDER),
        "fresh_report_generation": True,
        "selections": list(selections),
        "candidate_sha256s": {
            selection: {
                engine: _sha256_text(candidates[selection][engine]) for engine in ENGINE_ORDER
            }
            for selection in selections
        },
        "candidate_count": candidate_count,
        "examples_per_candidate": 20,
        "fresh_report_calls": example_count,
        "green_calls": example_count,
        "model": config.model.model,
        "provider": config.model.provider,
        "temperature": config.model.temperature,
        "top_p": config.model.top_p,
        "reasoning_effort": config.model.report_reasoning_effort,
        "report_max_tokens": config.model.report_max_tokens,
        "selection_rescore_budget_semantics": UPSTREAM_VOTE_BUDGET_SEMANTICS,
        "selection_rescore_budget_enforced": False,
        "selection_rescore_usage_is_reported_separately": True,
        "max_parallel_candidates": max_workers,
        "green_model": GREEN_MODEL_NAME,
        "green_source_commit": GREEN_SOURCE_COMMIT,
        "green_service_contract": GREEN_SERVICE_CONTRACT,
    }


def _finish_reason(response: Any) -> str | None:
    choices = response.raw.get("choices") if isinstance(response.raw, Mapping) else None
    first = choices[0] if isinstance(choices, list) and choices else None
    if isinstance(first, Mapping) and first.get("finish_reason") is not None:
        return str(first["finish_reason"])
    return None


def _validate_report_checkpoint(
    payload: Any,
    *,
    selection: str,
    engine: str,
    candidate_sha256: str,
    example: Example,
) -> Mapping[str, Any]:
    expected = {
        "schema_version": SCHEMA_VERSION,
        "status": "generated",
        "selection": selection,
        "engine": engine,
        "candidate_sha256": candidate_sha256,
        "record_id": example.record_id,
        "reference_sha256": _sha256_text(example.report),
    }
    if not isinstance(payload, Mapping):
        raise RerankError("report checkpoint must be a JSON object")
    mismatch = {
        key: (payload.get(key), value)
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatch or not isinstance(payload.get("report"), str):
        raise RerankError(f"report checkpoint identity mismatch: {selection}/{engine}/{example.record_id}: {mismatch}")
    return payload


def _validate_score_checkpoint(
    payload: Any,
    *,
    selection: str,
    engine: str,
    candidate_sha256: str,
    example: Example,
    report_sha256: str,
) -> dict[str, Any]:
    expected = {
        "schema_version": SCHEMA_VERSION,
        "status": "scored",
        "selection": selection,
        "engine": engine,
        "candidate_sha256": candidate_sha256,
        "record_id": example.record_id,
        "reference_sha256": _sha256_text(example.report),
        "report_sha256": report_sha256,
        "green_model": GREEN_MODEL_NAME,
        "green_source_commit": GREEN_SOURCE_COMMIT,
        "metric_name": METRIC_NAME,
    }
    if not isinstance(payload, Mapping):
        raise RerankError("score checkpoint must be a JSON object")
    mismatch = {
        key: (payload.get(key), value)
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatch:
        raise RerankError(f"score checkpoint identity mismatch: {selection}/{engine}/{example.record_id}: {mismatch}")
    green = _unit_score(payload.get("green"), label="GREEN")
    rouge = _unit_score(payload.get("rouge_l_f1"), label="ROUGE-L F1")
    composite = _unit_score(payload.get("composite"), label="composite")
    if not math.isclose(composite, composite_score(green, rouge), rel_tol=0.0, abs_tol=1e-12):
        raise RerankError(f"stored composite equation mismatch: {selection}/{engine}/{example.record_id}")
    result = dict(payload)
    result.update({"green": green, "rouge_l_f1": rouge, "composite": composite})
    return result


def _generate_report(
    *,
    report_client: OpenRouterClient,
    ledger: DurableUsageLedger,
    config: PipelineConfig,
    selection: str,
    engine: str,
    prompt: str,
    candidate_sha256: str,
    example: Example,
    report_path: Path,
    max_transient_retries: int,
    retry_seconds: float,
) -> Mapping[str, Any]:
    messages = RadiologyCompositeEvaluator._messages(prompt, example)
    for attempt in range(max_transient_retries + 1):
        try:
            response = report_client.complete(
                messages,
                max_tokens=config.model.report_max_tokens,
                ledger=ledger,
                call_type="composite_rerank_report_generation",
                metadata={
                    "selection": selection,
                    "engine": engine,
                    "record_id": example.record_id,
                    "candidate_sha256": candidate_sha256,
                },
            )
            break
        except OpenRouterTransportError:
            if attempt >= max_transient_retries:
                raise
            delay = min(retry_seconds * (2**attempt), 30.0)
            print(
                f"RERANK_TRANSIENT_RETRY {selection} {engine} {example.record_id} "
                f"attempt={attempt + 1}/{max_transient_retries} wait={delay:.1f}s",
                flush=True,
            )
            time.sleep(delay)
    else:  # pragma: no cover - loop always returns or raises
        raise AssertionError("unreachable retry state")

    report = response.content.strip()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "generated",
        "selection": selection,
        "engine": engine,
        "candidate_sha256": candidate_sha256,
        "record_id": example.record_id,
        "reference_sha256": _sha256_text(example.report),
        "report": report,
        "report_sha256": _sha256_text(report),
        "finish_reason": _finish_reason(response),
        "generation": {
            "model": response.model,
            "provider": response.provider,
            "temperature": config.model.temperature,
            "top_p": config.model.top_p,
            "reasoning_effort": config.model.report_reasoning_effort,
            "max_tokens": config.model.report_max_tokens,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "reasoning_tokens": response.usage.reasoning_tokens,
            "cached_tokens": response.usage.cached_tokens,
            "total_tokens": response.usage.total_tokens,
            "cost_usd": str(response.usage.cost),
            "response_id": response.response_id,
        },
        "generated_at": _utc_now(),
    }
    atomic_write_json(report_path, payload)
    return payload


def _score_report(
    *,
    green_client: GreenClient | BatchGreenClient,
    report_payload: Mapping[str, Any],
    selection: str,
    engine: str,
    candidate_sha256: str,
    example: Example,
    score_path: Path,
) -> dict[str, Any]:
    report = str(report_payload["report"])
    if report:
        green = green_client.score(example.report, report)
        rouge = rouge_l_f1(example.report, report)
        composite = composite_score(green, rouge)
        error = None
    else:
        green = rouge = composite = 0.0
        error = "empty_report"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "scored",
        "selection": selection,
        "engine": engine,
        "candidate_sha256": candidate_sha256,
        "record_id": example.record_id,
        "reference_sha256": _sha256_text(example.report),
        "report_sha256": _sha256_text(report),
        "green_model": GREEN_MODEL_NAME,
        "green_source_commit": GREEN_SOURCE_COMMIT,
        "green_service_contract": GREEN_SERVICE_CONTRACT,
        "metric_name": METRIC_NAME,
        "equation": "(GREEN + ROUGE_L_F1) / 2",
        "green": green,
        "rouge_l_f1": rouge,
        "composite": composite,
        "finish_reason": report_payload.get("finish_reason"),
        "error": error,
        "scored_at": _utc_now(),
    }
    atomic_write_json(score_path, payload)
    return payload


def evaluate_candidate(
    *,
    output_root: Path,
    selection: Selection,
    engine: str,
    prompt: str,
    report_client: OpenRouterClient | None,
    green_client: GreenClient | BatchGreenClient | None,
    config: PipelineConfig,
    max_transient_retries: int,
    retry_seconds: float,
    audit_only: bool,
) -> dict[str, Any]:
    candidate_sha256 = _sha256_text(prompt)
    candidate_dir = output_root / "evaluations" / selection.name / engine
    reports_dir = candidate_dir / "reports"
    scores_dir = candidate_dir / "scores"
    reports_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = candidate_dir / "usage_ledger.json"
    if not ledger_path.is_file() and any(reports_dir.glob("*.json")):
        raise RerankError(
            "report checkpoints exist without their durable usage ledger: "
            f"{candidate_dir}"
        )
    ledger = DurableUsageLedger(
        snapshot_path=ledger_path,
        name=f"composite_rerank.{selection.name}.{engine}",
        input_usd_per_million=config.model.input_usd_per_million,
        output_usd_per_million=config.model.output_usd_per_million,
        jsonl_path=candidate_dir / "usage.jsonl",
        read_only=audit_only,
    )

    rows: list[dict[str, Any]] = []
    for index, example in enumerate(selection.examples, start=1):
        if not _SAFE_RECORD_ID.fullmatch(example.record_id):
            raise RerankError(f"unsafe record_id: {example.record_id!r}")
        report_path = reports_dir / f"{example.record_id}.json"
        score_path = scores_dir / f"{example.record_id}.json"

        if report_path.is_file():
            report_payload = _validate_report_checkpoint(
                read_json(report_path),
                selection=selection.name,
                engine=engine,
                candidate_sha256=candidate_sha256,
                example=example,
            )
        else:
            if audit_only or report_client is None:
                raise RerankError(f"missing report checkpoint: {report_path}")
            report_payload = _generate_report(
                report_client=report_client,
                ledger=ledger,
                config=config,
                selection=selection.name,
                engine=engine,
                prompt=prompt,
                candidate_sha256=candidate_sha256,
                example=example,
                report_path=report_path,
                max_transient_retries=max_transient_retries,
                retry_seconds=retry_seconds,
            )

        report_sha256 = _sha256_text(str(report_payload["report"]))
        if score_path.is_file():
            score_payload = _validate_score_checkpoint(
                read_json(score_path),
                selection=selection.name,
                engine=engine,
                candidate_sha256=candidate_sha256,
                example=example,
                report_sha256=report_sha256,
            )
        else:
            if audit_only or green_client is None:
                raise RerankError(f"missing score checkpoint: {score_path}")
            score_payload = _score_report(
                green_client=green_client,
                report_payload=report_payload,
                selection=selection.name,
                engine=engine,
                candidate_sha256=candidate_sha256,
                example=example,
                score_path=score_path,
            )

        rows.append(
            {
                "record_id": example.record_id,
                "green": score_payload["green"],
                "rouge_l_f1": score_payload["rouge_l_f1"],
                "composite": score_payload["composite"],
                "finish_reason": score_payload.get("finish_reason"),
                "error": score_payload.get("error"),
                "report_path": report_path.relative_to(output_root).as_posix(),
                "score_path": score_path.relative_to(output_root).as_posix(),
            }
        )
        print(
            f"RERANK_ROW {selection.name} {engine} {index}/{len(selection.examples)} "
            f"composite={float(score_payload['composite']):.6f}",
            flush=True,
        )

    expected_ids = [example.record_id for example in selection.examples]
    if [row["record_id"] for row in rows] != expected_ids:
        raise RerankError(f"candidate row order/coverage mismatch: {selection.name}/{engine}")
    count = len(rows)
    mean_green = sum(float(row["green"]) for row in rows) / count
    mean_rouge = sum(float(row["rouge_l_f1"]) for row in rows) / count
    mean_composite = sum(float(row["composite"]) for row in rows) / count
    if not math.isclose(
        mean_composite,
        composite_score(mean_green, mean_rouge),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RerankError(f"candidate aggregate equation mismatch: {selection.name}/{engine}")

    ledger_payload = ledger.snapshot()
    if ledger_payload.get("reservations"):
        raise RerankError(f"candidate completed with an open reservation: {selection.name}/{engine}")
    if int(ledger_payload.get("completed_calls", -1)) < count:
        raise RerankError(
            "usage ledger has fewer successful generations than report checkpoints: "
            f"{selection.name}/{engine}"
        )
    result = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "protocol": PROTOCOL_NAME,
        "selection": selection.name,
        "engine": engine,
        "candidate_sha256": candidate_sha256,
        "metric_name": METRIC_NAME,
        "equation": "mean_i((GREEN_i + ROUGE_L_F1_i) / 2)",
        "num_examples": count,
        "record_ids": expected_ids,
        "mean_green": mean_green,
        "mean_rouge_l_f1": mean_rouge,
        "mean_composite": mean_composite,
        "empty_report_count": sum(row["error"] == "empty_report" for row in rows),
        "length_finish_count": sum(row["finish_reason"] == "length" for row in rows),
        "per_example": rows,
        "selection_rescore_usage": {
            **ledger_payload,
            "used_tokens": int(ledger_payload.get("used_tokens", 0)),
            "used_usd": str(ledger_payload.get("used_cost_usd", "0")),
        },
        "completed_at": _utc_now(),
    }
    atomic_write_json(candidate_dir / "candidate_result.json", result)
    print(
        f"RERANK_CANDIDATE_COMPLETE {selection.name} {engine} "
        f"green={mean_green:.6f} rouge={mean_rouge:.6f} composite={mean_composite:.6f}",
        flush=True,
    )
    return result


def write_decision(
    *,
    output_root: Path,
    selection: str,
    prompts: Mapping[str, str],
    results: Mapping[str, Mapping[str, Any]],
    config: PipelineConfig,
) -> dict[str, Any]:
    if set(results) != set(ENGINE_ORDER):
        raise RerankError(f"decision requires all three engines: {selection}")
    digests = {engine: _sha256_text(prompts[engine]) for engine in ENGINE_ORDER}
    scores = {
        engine: {
            "mean_green": _unit_score(results[engine]["mean_green"], label="mean GREEN"),
            "mean_rouge_l_f1": _unit_score(
                results[engine]["mean_rouge_l_f1"], label="mean ROUGE-L F1"
            ),
            "mean_composite": _unit_score(
                results[engine]["mean_composite"], label="mean composite"
            ),
            "num_examples": int(results[engine]["num_examples"]),
            "empty_report_count": int(results[engine]["empty_report_count"]),
            "length_finish_count": int(results[engine]["length_finish_count"]),
            "observed_rescore_tokens": int(
                results[engine]["selection_rescore_usage"]["used_tokens"]
            ),
            "observed_rescore_usd": str(
                results[engine]["selection_rescore_usage"]["used_usd"]
            ),
            "unknown_dispatch_token_upper_bound": int(
                results[engine]["selection_rescore_usage"][
                    "unknown_dispatch_token_upper_bound"
                ]
            ),
            "unknown_dispatch_cost_usd_upper_bound": str(
                results[engine]["selection_rescore_usage"][
                    "unknown_dispatch_cost_usd_upper_bound"
                ]
            ),
        }
        for engine in ENGINE_ORDER
    }
    if any(row["num_examples"] != 20 for row in scores.values()):
        raise RerankError(f"decision requires exactly 20 examples per candidate: {selection}")
    winner = max(ENGINE_ORDER, key=lambda engine: scores[engine]["mean_composite"])
    decision = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "selection": selection,
        "metric_name": METRIC_NAME,
        "equation": EQUATION,
        "tie_order": list(ENGINE_ORDER),
        "candidate_sha256s": digests,
        "scores": scores,
        "winner": winner,
        "winner_candidate_sha256": digests[winner],
        "evaluation_protocol": {
            "name": PROTOCOL_NAME,
            "upstream_gepa_omni_commit": UPSTREAM_GEPA_OMNI_COMMIT,
            "fresh_report_generation": True,
            "matched_record_ids": True,
            "examples_per_candidate": 20,
            "model": config.model.model,
            "provider": config.model.provider,
            "temperature": config.model.temperature,
            "top_p": config.model.top_p,
            "reasoning_effort": config.model.report_reasoning_effort,
            "report_max_tokens": config.model.report_max_tokens,
            "green_model": GREEN_MODEL_NAME,
            "green_source_commit": GREEN_SOURCE_COMMIT,
            "rouge_use_stemmer": True,
            "selection_rescore_budget_semantics": UPSTREAM_VOTE_BUDGET_SEMANTICS,
            "selection_rescore_budget_enforced": False,
            "selection_rescore_usage_is_reported_separately": True,
        },
        "completed_at": _utc_now(),
    }
    handoff = output_root / "phase2_handoff" / selection / "composite_decisions" / f"{selection}.json"
    atomic_write_json(handoff, decision)
    winner_dir = output_root / "winners" / selection
    winner_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        winner_dir / f"winner_prompt_{selection}.txt",
        prompts[winner].strip() + "\n",
    )
    atomic_write_json(winner_dir / "winner.json", decision)
    print(
        f"RERANK_WINNER {selection} engine={winner} "
        f"composite={scores[winner]['mean_composite']:.6f}",
        flush=True,
    )
    return decision


def _write_global_outputs(output_root: Path, decisions: Mapping[str, Mapping[str, Any]]) -> Path:
    rows: list[dict[str, Any]] = []
    for selection in EXPECTED_SELECTIONS:
        if selection not in decisions:
            continue
        decision = decisions[selection]
        winner = str(decision["winner"])
        row: dict[str, Any] = {
            "selection": selection,
            "winner": winner,
            "winner_candidate_sha256": decision["winner_candidate_sha256"],
            "winner_mean_green": decision["scores"][winner]["mean_green"],
            "winner_mean_rouge_l_f1": decision["scores"][winner]["mean_rouge_l_f1"],
            "winner_mean_composite": decision["scores"][winner]["mean_composite"],
        }
        for engine in ENGINE_ORDER:
            row[f"{engine}_mean_green"] = decision["scores"][engine]["mean_green"]
            row[f"{engine}_mean_rouge_l_f1"] = decision["scores"][engine]["mean_rouge_l_f1"]
            row[f"{engine}_mean_composite"] = decision["scores"][engine]["mean_composite"]
        rows.append(row)

    fieldnames = [
        "selection",
        "winner",
        "winner_candidate_sha256",
        "winner_mean_green",
        "winner_mean_rouge_l_f1",
        "winner_mean_composite",
        *[
            f"{engine}_{metric}"
            for engine in ENGINE_ORDER
            for metric in ("mean_green", "mean_rouge_l_f1", "mean_composite")
        ],
    ]
    _atomic_write_csv(output_root / "winner_summary.csv", rows, fieldnames)
    atomic_write_json(
        output_root / "winner_summary.json",
        {
            "schema_version": SCHEMA_VERSION,
            "status": "complete" if len(rows) == len(EXPECTED_SELECTIONS) else "partial",
            "metric_name": METRIC_NAME,
            "equation": EQUATION,
            "tie_order": list(ENGINE_ORDER),
            "selection_count": len(rows),
            "decisions": {selection: decisions[selection] for selection in decisions},
            "written_at": _utc_now(),
        },
    )
    candidate_count = sum(len(decision["scores"]) for decision in decisions.values())
    evaluated_rows = sum(
        int(score["num_examples"])
        for decision in decisions.values()
        for score in decision["scores"].values()
    )
    used_tokens = sum(
        int(score["observed_rescore_tokens"])
        for decision in decisions.values()
        for score in decision["scores"].values()
    )
    used_usd = sum(
        (
            Decimal(str(score["observed_rescore_usd"]))
            for decision in decisions.values()
            for score in decision["scores"].values()
        ),
        Decimal(0),
    )
    unknown_tokens = sum(
        int(score["unknown_dispatch_token_upper_bound"])
        for decision in decisions.values()
        for score in decision["scores"].values()
    )
    unknown_usd = sum(
        (
            Decimal(str(score["unknown_dispatch_cost_usd_upper_bound"]))
            for decision in decisions.values()
            for score in decision["scores"].values()
        ),
        Decimal(0),
    )
    complete = (
        len(decisions) == len(EXPECTED_SELECTIONS)
        and candidate_count == len(EXPECTED_SELECTIONS) * len(ENGINE_ORDER)
        and evaluated_rows == len(EXPECTED_SELECTIONS) * len(ENGINE_ORDER) * 20
    )
    atomic_write_json(
        output_root / "rerank_audit.json",
        {
            "schema_version": SCHEMA_VERSION,
            "status": "pass" if complete else "partial",
            "selection_count": len(decisions),
            "expected_selection_count": len(EXPECTED_SELECTIONS),
            "candidate_count": candidate_count,
            "expected_candidate_count": len(EXPECTED_SELECTIONS) * len(ENGINE_ORDER),
            "evaluated_candidate_example_rows": evaluated_rows,
            "expected_candidate_example_rows": len(EXPECTED_SELECTIONS) * len(ENGINE_ORDER) * 20,
            "observed_rescore_tokens": used_tokens,
            "observed_rescore_usd": str(used_usd),
            "unknown_dispatch_token_upper_bound": unknown_tokens,
            "unknown_dispatch_cost_usd_upper_bound": str(unknown_usd),
            "selection_rescore_budget_semantics": UPSTREAM_VOTE_BUDGET_SEMANTICS,
            "selection_rescore_budget_enforced": False,
            "selection_rescore_usage_is_reported_separately": True,
            "all_candidate_sha256s_verified": True,
            "all_composites_recomputed": True,
            "equation": EQUATION,
            "audited_at": _utc_now(),
        },
    )

    destination = output_root / "phase2_composite_decisions_handoff.zip"
    temporary = destination.with_suffix(".zip.tmp")
    temporary.unlink(missing_ok=True)
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        handoff_root = output_root / "phase2_handoff"
        for path in sorted(handoff_root.rglob("*")):
            if path.is_file():
                # Extract this ZIP directly into the laptop campaign base so
                # every decision lands at <selection>/composite_decisions/.
                archive.write(path, path.relative_to(handoff_root).as_posix())
        for name in (
            "winner_summary.csv",
            "winner_summary.json",
            "provider_preflight.json",
            "rerank_manifest.json",
            "rerank_audit.json",
        ):
            path = output_root / name
            if path.is_file():
                archive.write(path, f"rerank_metadata/{name}")
    os.replace(temporary, destination)
    return destination


def _selected_names(values: Iterable[str] | None) -> tuple[str, ...]:
    requested = tuple(values or EXPECTED_SELECTIONS)
    if not requested:
        raise RerankError("at least one selection is required")
    unknown = sorted(set(requested) - set(EXPECTED_SELECTIONS))
    if unknown:
        raise RerankError(f"unknown selections: {unknown}")
    if len(set(requested)) != len(requested):
        raise RerankError("selections must not contain duplicates")
    return tuple(name for name in EXPECTED_SELECTIONS if name in requested)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--phase1-base", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--green-url",
        default=None,
        help=(
            f"GREEN endpoint URL. Falls back to the {GREEN_URL_ENV} environment "
            "variable, then prompts interactively if neither is set."
        ),
    )
    parser.add_argument(
        "--green-api-style",
        choices=["official", "batch"],
        default="official",
        help=(
            "'official' (default) requires the pinned single-pair GREEN service "
            "contract (source_commit/contract verified). 'batch' talks to a "
            "pre-existing X-API-Key batch-array GREEN service instead; its "
            "identity cannot be verified and every such run records "
            "identity_verified=false in green_health.json."
        ),
    )
    parser.add_argument("--selections", nargs="+", choices=EXPECTED_SELECTIONS)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--max-transient-retries", type=int, default=5)
    parser.add_argument("--retry-seconds", type=float, default=2.0)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--confirm-paid-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.preflight_only and args.audit_only:
        raise SystemExit("--preflight-only and --audit-only are mutually exclusive")
    if args.max_workers <= 0 or args.max_workers > len(ENGINE_ORDER):
        raise SystemExit(f"--max-workers must be in [1, {len(ENGINE_ORDER)}]")
    if args.max_transient_retries < 0 or args.retry_seconds < 0:
        raise SystemExit("retry settings must be non-negative")

    workspace_root = args.workspace_root.resolve()
    dataset_root = (args.dataset_root or workspace_root / "dataset_jsonl").resolve()
    phase1_base = args.phase1_base.resolve()
    output_root = args.output_root.resolve()
    config = _load_config(args.config.resolve())
    selections = _selected_names(args.selections)
    loaded = load_training_selections(dataset_root)
    hashes = _dataset_hashes(dataset_root)
    prompts_by_selection: dict[str, dict[str, str]] = {}
    digests_by_selection: dict[str, dict[str, str]] = {}
    for selection in selections:
        prompts, digests = load_phase1_candidates(
            phase1_base=phase1_base,
            selection=selection,
            config=config,
            dataset_hashes=hashes,
        )
        prompts_by_selection[selection] = prompts
        digests_by_selection[selection] = digests

    plan = build_plan(
        selections=selections,
        candidates=prompts_by_selection,
        config=config,
        max_workers=args.max_workers,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        **plan,
        "rerank_driver_sha256": _sha256_file(Path(__file__).resolve()),
        "dataset_sha256s": hashes,
        "phase1_candidate_sha256s": digests_by_selection,
        "config": config.to_dict(),
    }
    manifest_identity = _sha256_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), default=str)
    )
    manifest["identity_sha256"] = manifest_identity
    manifest_path = output_root / "rerank_manifest.json"
    existing_manifest = read_json(manifest_path, None)
    if existing_manifest is not None and existing_manifest.get("identity_sha256") != manifest_identity:
        raise RerankError(
            f"rerank output identity mismatch; use a new Drive RUN_ID: {manifest_path}"
        )
    if existing_manifest is None:
        manifest["created_at"] = _utc_now()
        atomic_write_json(manifest_path, manifest)

    client: OpenRouterClient | None = None
    report_client: OpenRouterClient | None = None
    green_client: GreenClient | BatchGreenClient | None = None
    if not args.audit_only:
        client = OpenRouterClient(config.model)
        provider = preflight_with_registered_price_ceiling(client)
        provider_record = {
            "schema_version": SCHEMA_VERSION,
            "checked_at": _utc_now(),
            "phase1_config_remains_immutable": True,
            **provider,
        }
        atomic_write_json(output_root / "provider_preflight.json", provider_record)
        green_client_cls = BatchGreenClient if args.green_api_style == "batch" else GreenClient
        green_client = green_client_cls(base_url=resolve_green_url(args.green_url), timeout=1800.0, retries=2)
        health = green_client.health()
        print(
            json.dumps(
                {
                    "plan": plan,
                    "provider_preflight": provider_record,
                    "green_health": {
                        "status": health.status,
                        "ready": health.ready,
                        "model": health.model,
                        "source_commit": health.source_commit,
                        "contract": health.contract,
                        "api_style": health.api_style,
                        "identity_verified": health.identity_verified,
                    },
                },
                indent=2,
                default=str,
            )
        )
        if args.preflight_only:
            print("RERANK_PREFLIGHT_OK")
            return 0
        if not args.confirm_paid_run:
            raise SystemExit("Refusing 480-call rerank without --confirm-paid-run")
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise SystemExit("OPENROUTER_API_KEY is not set")
        report_client = make_report_client(client)
    elif args.preflight_only:
        raise AssertionError("mutually exclusive options were already checked")

    decisions: dict[str, dict[str, Any]] = {}
    for selection_name in selections:
        print(f"\nRERANK_SELECTION_START {selection_name}", flush=True)
        selection = loaded[selection_name]
        results: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(
            max_workers=args.max_workers,
            thread_name_prefix=f"rerank-{selection_name.lower()}",
        ) as pool:
            futures = {
                pool.submit(
                    evaluate_candidate,
                    output_root=output_root,
                    selection=selection,
                    engine=engine,
                    prompt=prompts_by_selection[selection_name][engine],
                    report_client=report_client,
                    green_client=green_client,
                    config=config,
                    max_transient_retries=args.max_transient_retries,
                    retry_seconds=args.retry_seconds,
                    audit_only=args.audit_only,
                ): engine
                for engine in ENGINE_ORDER
            }
            for future in as_completed(futures):
                engine = futures[future]
                results[engine] = future.result()
        ordered = {engine: results[engine] for engine in ENGINE_ORDER}
        decisions[selection_name] = write_decision(
            output_root=output_root,
            selection=selection_name,
            prompts=prompts_by_selection[selection_name],
            results=ordered,
            config=config,
        )

    handoff_zip = _write_global_outputs(output_root, decisions)
    print(
        json.dumps(
            {
                "status": "complete" if len(decisions) == len(selections) else "partial",
                "selections": list(decisions),
                "winners": {name: row["winner"] for name, row in decisions.items()},
                "winner_summary": str(output_root / "winner_summary.csv"),
                "handoff_zip": str(handoff_zip),
            },
            indent=2,
        )
    )
    print("RERANK_AUDIT_OK" if args.audit_only else "RERANK_COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
