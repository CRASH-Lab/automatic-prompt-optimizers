#!/usr/bin/env python3
"""Read-only, fail-closed audit of completed radiology Omni Phase-1 stages.

This module intentionally lives outside :mod:`radiology_omni`: adding or
running it does not change the implementation fingerprint stored in an active
run manifest.  It performs no network calls and never writes into the run.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence


ENGINES = ("gepa", "autoresearch", "meta_harness")
SEED_PROMPT = (
    "You are a seasoned radiology reporting assistant.\n"
    "Generate a clean radiology report for the given modality using the keywords. "
    "Return only the final report."
)
SEED_SHA256 = hashlib.sha256(SEED_PROMPT.encode("utf-8")).hexdigest()
COMPLETION_GUARD_VERSION = 1
SCORE_TOLERANCE = 1e-12


class AuditFailure(RuntimeError):
    """An artifact cannot prove the claimed completed-stage result."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AuditFailure(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise AuditFailure(f"missing required artifact: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle, object_pairs_hook=_reject_duplicate_keys)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AuditFailure(f"cannot parse JSON artifact {path}: {exc}") from exc


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise AuditFailure(f"missing required JSONL artifact: {path}")
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for number, raw in enumerate(handle, start=1):
                if not raw.strip():
                    raise AuditFailure(f"blank JSONL row at {path}:{number}")
                try:
                    row = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
                except (json.JSONDecodeError, AuditFailure) as exc:
                    raise AuditFailure(f"malformed JSONL row at {path}:{number}: {exc}") from exc
                if not isinstance(row, dict):
                    raise AuditFailure(f"JSONL row is not an object at {path}:{number}")
                rows.append(row)
    except (OSError, UnicodeError) as exc:
        raise AuditFailure(f"cannot read JSONL artifact {path}: {exc}") from exc
    return rows


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise AuditFailure(f"cannot hash artifact {path}: {exc}") from exc
    return digest.hexdigest()


def canonical_candidate(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise AuditFailure(f"{label} candidate must be text")
    candidate = value.strip()
    if not candidate:
        raise AuditFailure(f"{label} candidate is empty")
    if len(candidate) > 250_000:
        raise AuditFailure(f"{label} candidate exceeds 250,000 characters")
    return candidate


def candidate_sha256(value: str) -> str:
    return sha256_bytes(value.strip().encode("utf-8"))


def finite_score(value: Any, *, label: str) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise AuditFailure(f"{label} is not numeric") from exc
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise AuditFailure(f"{label} must be finite and in [0, 1], got {score!r}")
    return score


def integer(value: Any, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AuditFailure(f"{label} must be an integer")
    parsed = value
    if parsed < minimum:
        raise AuditFailure(f"{label} must be an integer >= {minimum}")
    return parsed


def decimal(value: Any, *, label: str) -> Decimal:
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise AuditFailure(f"{label} is not a decimal") from exc
    if not parsed.is_finite() or parsed < 0:
        raise AuditFailure(f"{label} must be a finite non-negative decimal")
    return parsed


def safe_path(root: Path, relative: Any, *, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise AuditFailure(f"{label} must be a non-empty relative path")
    raw = Path(relative)
    if raw.is_absolute() or any(part in {"", ".", ".."} for part in raw.parts):
        raise AuditFailure(f"unsafe {label}: {relative!r}")
    target = (root / raw).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError as exc:
        raise AuditFailure(f"{label} escapes the output root: {relative!r}") from exc
    return target


def same_score(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=SCORE_TOLERANCE, abs_tol=SCORE_TOLERANCE)


@dataclass(frozen=True)
class DatasetSelection:
    name: str
    records: dict[str, dict[str, str]]
    source_path: Path


@dataclass(frozen=True)
class EvaluationEpisode:
    candidate_sha256: str
    candidate: str
    rows: tuple[dict[str, Any], ...]
    complete: bool
    mean_score: float | None


def _selection_dataset_path(dataset_root: Path, name: str) -> Path:
    try:
        modality, radiologist = name.split("_", maxsplit=1)
    except ValueError as exc:
        raise AuditFailure(f"invalid selection name: {name!r}") from exc
    return dataset_root / modality / "train" / radiologist / f"{radiologist}_train.jsonl"


def load_dataset_selection(dataset_root: Path, name: str) -> DatasetSelection:
    path = _selection_dataset_path(dataset_root, name)
    rows = load_jsonl(path)
    records: dict[str, dict[str, str]] = {}
    for index, row in enumerate(rows, start=1):
        required = ("record_id", "modality", "radiologist", "keywords", "report")
        for field in required:
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise AuditFailure(f"{path}:{index}: invalid {field!r}")
        record_id = row["record_id"].strip()
        if record_id in records:
            raise AuditFailure(f"duplicate training record_id {record_id!r} in {path}")
        if "_test_" in record_id.casefold():
            raise AuditFailure(f"sealed test record found in training audit input: {record_id}")
        records[record_id] = {field: row[field].strip() for field in required}
    if len(records) != 20:
        raise AuditFailure(f"{name} must contain exactly 20 training records, found {len(records)}")
    return DatasetSelection(name=name, records=records, source_path=path)


def validate_full_info(info: Any, dataset: DatasetSelection, *, label: str) -> None:
    if not isinstance(info, Mapping):
        raise AuditFailure(f"{label} info must be an object")
    if info.get("full_selection") is not True:
        raise AuditFailure(f"{label} is not marked as a full-selection evaluation")
    if integer(info.get("num_examples"), label=f"{label}.num_examples") != len(dataset.records):
        raise AuditFailure(f"{label} does not contain all training examples")
    scores = info.get("per_example_scores")
    if not isinstance(scores, Mapping) or set(scores) != set(dataset.records):
        raise AuditFailure(f"{label}.per_example_scores does not cover the exact training set")
    for record_id, value in scores.items():
        finite_score(value, label=f"{label}.per_example_scores[{record_id!r}]")


def evaluation_episodes(
    path: Path,
    dataset: DatasetSelection,
) -> list[EvaluationEpisode]:
    rows = load_jsonl(path)
    expected_order = list(dataset.records)
    validated_rows: list[dict[str, Any]] = []

    for index, row in enumerate(rows, start=1):
        label = f"{path}:{index}"
        if row.get("metric_mode") != "rouge_l_f1":
            raise AuditFailure(f"{label}: metric_mode must be rouge_l_f1")
        if row.get("selection") != dataset.name:
            raise AuditFailure(f"{label}: selection mismatch")
        record_id = row.get("record_id")
        if not isinstance(record_id, str) or record_id not in dataset.records:
            raise AuditFailure(f"{label}: unknown training record_id {record_id!r}")
        if row.get("reference") != dataset.records[record_id]["report"]:
            raise AuditFailure(f"{label}: reference does not match checked-in ground truth")
        candidate_raw = row.get("candidate")
        if not isinstance(candidate_raw, str):
            raise AuditFailure(f"{label}: candidate must be text")
        normalized = candidate_raw.strip()
        digest = sha256_bytes(normalized.encode("utf-8"))
        if row.get("candidate_sha256") != digest:
            raise AuditFailure(f"{label}: candidate SHA-256 mismatch")
        scores = row.get("scores")
        if not isinstance(scores, Mapping) or set(scores) != {"rouge_l_f1"}:
            raise AuditFailure(f"{label}: scores must contain only rouge_l_f1")
        score = finite_score(scores["rouge_l_f1"], label=f"{label}.rouge_l_f1")
        if not isinstance(row.get("report"), str):
            raise AuditFailure(f"{label}: report must be text")
        row = dict(row)
        row["_audit_score"] = score
        validated_rows.append(row)

    # A GEPA candidate can receive a small minibatch evaluation immediately
    # before (or after) its full validation pass.  Those rows have the same
    # candidate digest, so splitting merely on a repeated record ID can cut a
    # genuine 20-record pass in half.  Full-selection evaluations in this
    # pipeline traverse the checked-in dataset order.  Find those exact,
    # contiguous windows inside each same-candidate block; this also avoids
    # inventing shifted "episodes" when the same candidate is fully evaluated
    # twice back-to-back.
    episodes: list[EvaluationEpisode] = []
    block_start = 0
    while block_start < len(validated_rows):
        digest = str(validated_rows[block_start]["candidate_sha256"])
        block_end = block_start + 1
        while (
            block_end < len(validated_rows)
            and validated_rows[block_end]["candidate_sha256"] == digest
        ):
            block_end += 1
        block = validated_rows[block_start:block_end]
        complete_windows = 0
        window_size = len(expected_order)
        for start in range(0, len(block) - window_size + 1):
            window = block[start : start + window_size]
            if [str(row["record_id"]) for row in window] != expected_order:
                continue
            complete_windows += 1
            episodes.append(
                EvaluationEpisode(
                    candidate_sha256=digest,
                    candidate=str(window[0]["candidate"]).strip(),
                    rows=tuple(window),
                    complete=True,
                    mean_score=sum(float(row["_audit_score"]) for row in window)
                    / window_size,
                )
            )
        if complete_windows == 0:
            episodes.append(
                EvaluationEpisode(
                    candidate_sha256=digest,
                    candidate=str(block[0]["candidate"]).strip(),
                    rows=tuple(block),
                    complete=False,
                    mean_score=None,
                )
            )
        block_start = block_end
    if not episodes:
        raise AuditFailure(f"evaluation log is empty: {path}")
    return episodes


def verify_best_evaluation(
    episodes: Sequence[EvaluationEpisode],
    *,
    candidate: str,
    score: float,
    label: str,
    recompute_rouge: bool,
) -> dict[str, Any]:
    digest = candidate_sha256(candidate)
    full = [episode for episode in episodes if episode.complete]
    matching = [
        episode
        for episode in full
        if episode.candidate_sha256 == digest
        and episode.mean_score is not None
        and same_score(episode.mean_score, score)
    ]
    if not matching:
        observed = [
            episode.mean_score
            for episode in full
            if episode.candidate_sha256 == digest
        ]
        raise AuditFailure(
            f"{label}: best candidate lacks a complete 20-record evaluation matching "
            f"best_score={score}; observed={observed}"
        )
    higher = [
        episode
        for episode in full
        if episode.mean_score is not None
        and episode.mean_score > score
        and not same_score(episode.mean_score, score)
    ]
    if higher:
        raise AuditFailure(
            f"{label}: {len(higher)} fully evaluated episode(s) score above the saved best"
        )

    recomputed = False
    if recompute_rouge:
        try:
            from rouge_score import rouge_scorer
        except ImportError as exc:
            raise AuditFailure(
                "--recompute-rouge requires the pinned project dependency rouge-score==0.1.2"
            ) from exc
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        values = [
            float(scorer.score(row["reference"], row["report"])["rougeL"].fmeasure)
            for row in matching[0].rows
        ]
        independent_mean = sum(values) / len(values)
        if not same_score(independent_mean, score):
            raise AuditFailure(
                f"{label}: independently recomputed ROUGE-L {independent_mean} "
                f"does not match {score}"
            )
        for row, value in zip(matching[0].rows, values):
            if not same_score(float(row["_audit_score"]), value):
                raise AuditFailure(f"{label}: a logged per-example ROUGE-L score is incorrect")
        recomputed = True
    return {
        "complete_episodes": len(full),
        "matching_best_episodes": len(matching),
        "rouge_independently_recomputed": recomputed,
    }


def _verify_ledger(
    ledger: Any,
    *,
    token_cap: int,
    token_floor: int,
    usd_cap: Decimal,
    label: str,
) -> tuple[int, Decimal]:
    if not isinstance(ledger, Mapping):
        raise AuditFailure(f"{label} ledger must be an object")
    if integer(ledger.get("token_limit"), label=f"{label}.token_limit") != token_cap:
        raise AuditFailure(f"{label} token cap mismatch")
    if decimal(ledger.get("cost_limit_usd"), label=f"{label}.cost_limit_usd") != usd_cap:
        raise AuditFailure(f"{label} USD cap mismatch")
    reservations = ledger.get("reservations")
    if reservations != []:
        raise AuditFailure(f"{label} completed ledger must have no in-flight reservations")
    used_tokens = integer(ledger.get("used_tokens"), label=f"{label}.used_tokens")
    used_usd = decimal(ledger.get("used_cost_usd"), label=f"{label}.used_cost_usd")
    if not token_floor <= used_tokens <= token_cap:
        raise AuditFailure(
            f"{label} token use {used_tokens} is outside [{token_floor}, {token_cap}]"
        )
    if used_usd > usd_cap:
        raise AuditFailure(f"{label} USD use {used_usd} exceeds {usd_cap}")
    return used_tokens, used_usd


def _verify_autoresearch(
    stage_dir: Path,
    dataset: DatasetSelection,
    candidate: str,
    score: float,
) -> None:
    workdir = stage_dir / "engine_state"
    state = load_json(workdir / "state.json")
    if not isinstance(state, Mapping):
        raise AuditFailure("AutoResearch state must be an object")
    if canonical_candidate(state.get("best_candidate"), label="AutoResearch state") != candidate:
        raise AuditFailure("AutoResearch state best candidate differs from result")
    if not same_score(finite_score(state.get("best_score"), label="AutoResearch best_score"), score):
        raise AuditFailure("AutoResearch state best score differs from result")
    best_path = workdir / "best_candidate.txt"
    if canonical_candidate(best_path.read_text(encoding="utf-8"), label=str(best_path)) != candidate:
        raise AuditFailure("AutoResearch best_candidate.txt differs from result")
    digest = candidate_sha256(candidate)
    evaluated = state.get("evaluated")
    row = evaluated.get(digest) if isinstance(evaluated, Mapping) else None
    if not isinstance(row, Mapping):
        raise AuditFailure("AutoResearch best candidate is absent from state.evaluated")
    if canonical_candidate(row.get("candidate"), label="AutoResearch evaluated") != candidate:
        raise AuditFailure("AutoResearch evaluated candidate mismatch")
    # ``state.evaluated`` is keyed by candidate digest.  If the agent proposes
    # the exact same prompt again, stochastic report generation can produce a
    # different score and the cache entry is overwritten, while ``best_score``
    # correctly retains the best observed full evaluation.  Require the cache
    # entry itself to be a valid full evaluation of this candidate, and prove
    # the selected score separately from the append-only trace and the raw
    # 20-example evaluation log below.
    finite_score(row.get("score"), label="AutoResearch evaluated score")
    validate_full_info(row.get("info"), dataset, label="AutoResearch state.evaluated best")
    traces = load_jsonl(workdir / "evaluations.jsonl")
    matches = []
    for trace in traces:
        if trace.get("kind") not in {"baseline", "proposal", "diagnostic_subset", "conversation_compaction"}:
            raise AuditFailure(f"unknown AutoResearch trace kind: {trace.get('kind')!r}")
        if trace.get("candidate_sha256") == digest and trace.get("kind") in {"baseline", "proposal"}:
            try:
                trace_score = finite_score(trace.get("score"), label="AutoResearch trace score")
                validate_full_info(trace.get("info"), dataset, label="AutoResearch best trace")
            except AuditFailure:
                continue
            if same_score(trace_score, score):
                matches.append(trace)
    if not matches:
        raise AuditFailure("AutoResearch best candidate has no matching full-selection trace")


def _verify_meta_harness(
    stage_dir: Path,
    dataset: DatasetSelection,
    candidate: str,
    score: float,
) -> None:
    workdir = stage_dir / "engine_state"
    frontier = load_json(workdir / "state" / "frontier.json")
    if not isinstance(frontier, Mapping):
        raise AuditFailure("Meta-Harness frontier must be an object")
    if canonical_candidate(frontier.get("best_candidate"), label="Meta-Harness frontier") != candidate:
        raise AuditFailure("Meta-Harness frontier best candidate differs from result")
    if not same_score(finite_score(frontier.get("best_score"), label="Meta-Harness best_score"), score):
        raise AuditFailure("Meta-Harness frontier best score differs from result")
    candidate_path = safe_path(workdir, frontier.get("best_candidate_path"), label="best_candidate_path")
    if not candidate_path.is_file():
        raise AuditFailure(f"Meta-Harness best candidate artifact is missing: {candidate_path}")
    if canonical_candidate(candidate_path.read_text(encoding="utf-8"), label=str(candidate_path)) != candidate:
        raise AuditFailure("Meta-Harness best candidate artifact differs from result")
    digest = candidate_sha256(candidate)
    traces = load_jsonl(workdir / "eval_traces.jsonl")
    matches = []
    for trace in traces:
        if trace.get("kind") not in {"baseline", "proposal"}:
            raise AuditFailure(f"unknown Meta-Harness trace kind: {trace.get('kind')!r}")
        if trace.get("candidate_sha256") != digest:
            continue
        trace_score = finite_score(trace.get("score"), label="Meta-Harness trace score")
        validate_full_info(trace.get("info"), dataset, label="Meta-Harness best trace")
        if same_score(trace_score, score):
            matches.append(trace)
    if not matches:
        raise AuditFailure("Meta-Harness best candidate has no matching full-selection trace")
    for pending_path in sorted((workdir / "state").glob("pending_eval_iter*.json")):
        pending = load_json(pending_path)
        rows = pending.get("candidates") if isinstance(pending, Mapping) else None
        if not isinstance(rows, list):
            raise AuditFailure(f"malformed Meta-Harness pending file: {pending_path}")
        for row in rows:
            status = row.get("status") if isinstance(row, Mapping) else None
            if status not in {"complete", "not_run_eval_limit"}:
                raise AuditFailure(f"unresolved Meta-Harness candidate in {pending_path}: {status!r}")


def _verify_gepa(stage_dir: Path, result: Mapping[str, Any]) -> None:
    state_path = stage_dir / "engine_state" / "gepa_state.bin"
    if not state_path.is_file() or state_path.stat().st_size <= 0:
        raise AuditFailure(f"GEPA state is missing or empty: {state_path}")
    metadata = result.get("metadata")
    if not isinstance(metadata, Mapping):
        raise AuditFailure("GEPA result metadata must be an object")
    integer(metadata.get("total_evals"), label="GEPA total_evals", minimum=1)


def _verify_registry(
    output_root: Path,
    selection: str,
    engine: str,
    candidate: str,
    score: float,
    *,
    required: bool,
) -> bool:
    registry_path = output_root / "phase1_candidates" / selection / "candidate_registry.json"
    if not registry_path.is_file():
        if required:
            raise AuditFailure(f"missing Phase-1 candidate registry: {registry_path}")
        return False
    registry = load_json(registry_path)
    if not isinstance(registry, Mapping):
        raise AuditFailure(f"candidate registry must be an object: {registry_path}")
    if (
        registry.get("schema_version") != 2
        or registry.get("selection") != selection
        or registry.get("optimization_metric") != "mean_rouge_l_f1"
        or registry.get("selection_status") != "pending_matched_composite_rerank"
    ):
        raise AuditFailure(f"candidate registry contract mismatch: {registry_path}")
    candidates = registry.get("candidates")
    if not isinstance(candidates, Mapping):
        raise AuditFailure(f"candidate registry has no candidates object: {registry_path}")
    if required and set(candidates) != set(ENGINES):
        raise AuditFailure(f"candidate registry must contain exactly {ENGINES}: {registry_path}")
    row = candidates.get(engine)
    if not isinstance(row, Mapping):
        raise AuditFailure(f"candidate registry is missing {engine}: {registry_path}")
    digest = candidate_sha256(candidate)
    if row.get("candidate_sha256") != digest:
        raise AuditFailure(f"registry candidate digest mismatch for {selection}/{engine}")
    if row.get("optimization_metric") != "mean_rouge_l_f1":
        raise AuditFailure(f"registry optimization metric mismatch for {selection}/{engine}")
    if not same_score(
        finite_score(row.get("optimization_score"), label="registry optimization_score"),
        score,
    ):
        raise AuditFailure(f"registry optimization score mismatch for {selection}/{engine}")
    prompt_path = safe_path(output_root, row.get("prompt_path"), label="registry prompt_path")
    if not prompt_path.is_file():
        raise AuditFailure(f"registry prompt is missing: {prompt_path}")
    raw_prompt = prompt_path.read_bytes()
    expected = (candidate + "\n").encode("utf-8")
    # ``Path.write_text`` uses the host platform's newline convention.  The
    # exported artifact is therefore CRLF on Windows even though JSON stores
    # the canonical candidate with LF.  Normalize only that representation;
    # every other byte must still match exactly.
    normalized_prompt = raw_prompt.replace(b"\r\n", b"\n")
    if normalized_prompt != expected:
        raise AuditFailure(f"exported prompt bytes differ from result for {selection}/{engine}")
    expected_result = (
        output_root / "stages" / "phase1" / engine / selection / "result.json"
    ).resolve()
    if safe_path(output_root, row.get("stage_result_path"), label="stage_result_path") != expected_result:
        raise AuditFailure(f"registry stage_result_path mismatch for {selection}/{engine}")
    return True


@dataclass
class AuditContext:
    output_root: Path
    dataset_root: Path
    manifest: Mapping[str, Any]
    token_cap: int
    token_floor: int
    usd_cap: Decimal
    allow_partial: bool
    recompute_rouge: bool


def audit_stage(context: AuditContext, selection_name: str, engine: str) -> dict[str, Any]:
    dataset = load_dataset_selection(context.dataset_root, selection_name)
    stage_dir = context.output_root / "stages" / "phase1" / engine / selection_name
    result_path = stage_dir / "result.json"
    result = load_json(result_path)
    if not isinstance(result, Mapping):
        raise AuditFailure(f"stage result must be an object: {result_path}")
    expected_identity = {
        "schema_version": 1,
        "phase": "phase1",
        "engine": engine,
        "selection": selection_name,
        "seed_candidate_sha256": SEED_SHA256,
    }
    for key, expected in expected_identity.items():
        if result.get(key) != expected:
            raise AuditFailure(f"{result_path}: {key} mismatch")
    candidate = canonical_candidate(result.get("best_candidate"), label=str(result_path))
    score = finite_score(result.get("best_score"), label=f"{result_path}.best_score")

    ledger_path = stage_dir / "ledger.json"
    ledger = load_json(ledger_path)
    used_tokens, used_usd = _verify_ledger(
        ledger,
        token_cap=context.token_cap,
        token_floor=context.token_floor,
        usd_cap=context.usd_cap,
        label=f"{selection_name}/{engine}",
    )
    embedded_ledger = result.get("ledger")
    if not isinstance(embedded_ledger, dict):
        raise AuditFailure("result is missing its embedded ledger snapshot")
    # A resumed StageLedger is reconstructed from persisted accounting and gets
    # a fresh diagnostic ``created_at`` timestamp.  That timestamp is not an
    # accounting invariant; compare every budget-relevant field instead.
    ledger_invariants = (
        "version",
        "name",
        "token_limit",
        "cost_limit_usd",
        "input_usd_per_million",
        "output_usd_per_million",
        "used_tokens",
        "used_cost_usd",
        "completed_calls",
        "rolled_back_calls",
        "forfeited_calls",
        "reservations",
    )
    mismatched_ledger_fields = [
        field
        for field in ledger_invariants
        if embedded_ledger.get(field) != ledger.get(field)
    ]
    if mismatched_ledger_fields:
        raise AuditFailure(
            f"embedded result ledger differs from {ledger_path} in fields: "
            + ", ".join(mismatched_ledger_fields)
        )

    stage_audit_path = stage_dir / "stage_audit.json"
    stage_audit = load_json(stage_audit_path)
    if result.get("stage_audit") != stage_audit:
        raise AuditFailure(f"embedded stage audit differs from {stage_audit_path}")
    expected_audit = {
        "phase": "phase1",
        "engine": engine,
        "selection": selection_name,
        "used_or_conservatively_reserved_tokens": used_tokens,
        "minimum_stage_tokens": context.token_floor,
        "token_cap": context.token_cap,
        "used_or_conservatively_reserved_usd": str(used_usd),
        "usd_cap": str(context.usd_cap),
        "within_budget": True,
        "within_required_token_band": True,
    }
    if not isinstance(stage_audit, Mapping):
        raise AuditFailure(f"stage audit must be an object: {stage_audit_path}")
    for key, expected in expected_audit.items():
        observed = stage_audit.get(key)
        if key in {"used_or_conservatively_reserved_usd", "usd_cap"}:
            if decimal(observed, label=f"stage_audit.{key}") != Decimal(expected):
                raise AuditFailure(f"stage audit {key} mismatch")
        elif observed != expected:
            raise AuditFailure(f"stage audit {key} mismatch")

    marker_path = (
        context.output_root
        / "checkpoints"
        / ".complete"
        / "phase1"
        / engine
        / f"{selection_name}.json"
    )
    marker = load_json(marker_path)
    if not isinstance(marker, Mapping):
        raise AuditFailure(f"completion marker must be an object: {marker_path}")
    metadata = marker.get("metadata")
    if marker.get("stage") != f"phase1/{engine}/{selection_name}" or not isinstance(metadata, Mapping):
        raise AuditFailure(f"completion marker contract mismatch: {marker_path}")
    if (
        integer(metadata.get("completion_guard_version"), label="completion_guard_version")
        != COMPLETION_GUARD_VERSION
        or integer(metadata.get("minimum_stage_tokens"), label="marker minimum_stage_tokens")
        != context.token_floor
        or integer(metadata.get("token_limit"), label="marker token_limit") != context.token_cap
        or integer(metadata.get("used_tokens"), label="marker used_tokens") != used_tokens
        or metadata.get("seed_candidate_sha256") != SEED_SHA256
        or not same_score(finite_score(metadata.get("best_score"), label="marker best_score"), score)
    ):
        raise AuditFailure(f"completion marker metadata mismatch: {marker_path}")

    episodes = evaluation_episodes(stage_dir / "evaluation_examples.jsonl", dataset)
    evaluation = verify_best_evaluation(
        episodes,
        candidate=candidate,
        score=score,
        label=f"{selection_name}/{engine}",
        recompute_rouge=context.recompute_rouge,
    )
    if engine == "gepa":
        _verify_gepa(stage_dir, result)
    elif engine == "autoresearch":
        _verify_autoresearch(stage_dir, dataset, candidate, score)
    elif engine == "meta_harness":
        _verify_meta_harness(stage_dir, dataset, candidate, score)
    else:
        raise AuditFailure(f"unsupported engine: {engine}")

    registry_verified = _verify_registry(
        context.output_root,
        selection_name,
        engine,
        candidate,
        score,
        required=not context.allow_partial,
    )
    return {
        "selection": selection_name,
        "engine": engine,
        "status": "pass",
        "best_candidate_sha256": candidate_sha256(candidate),
        "best_score": score,
        "used_tokens": used_tokens,
        "used_usd": str(used_usd),
        "candidate_registry_verified": registry_verified,
        **evaluation,
    }


def _manifest_context(
    output_root: Path,
    dataset_root: Path,
    *,
    allow_partial: bool,
    recompute_rouge: bool,
) -> tuple[AuditContext, tuple[str, ...]]:
    manifest_path = output_root / "run_manifest.json"
    manifest = load_json(manifest_path)
    if not isinstance(manifest, Mapping):
        raise AuditFailure("run manifest must be an object")
    identity = manifest.get("identity")
    if not isinstance(identity, Mapping):
        raise AuditFailure("run manifest identity must be an object")
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    if manifest.get("identity_sha256") != sha256_bytes(encoded):
        raise AuditFailure("run manifest identity_sha256 mismatch")
    config = manifest.get("config")
    if not isinstance(config, Mapping):
        raise AuditFailure("run manifest config must be an object")
    if config.get("optimization_metric_name") != "mean_rouge_l_f1":
        raise AuditFailure("run manifest optimization metric is not mean_rouge_l_f1")
    if tuple(config.get("engines") or ()) != ENGINES:
        raise AuditFailure(f"run manifest engines must be exactly {ENGINES}")
    budget = config.get("budget")
    if not isinstance(budget, Mapping):
        raise AuditFailure("run manifest budget must be an object")
    token_cap = integer(budget.get("per_engine_stage_tokens"), label="stage token cap", minimum=1)
    token_floor = integer(budget.get("minimum_stage_tokens"), label="stage token floor", minimum=1)
    usd_cap = decimal(budget.get("per_engine_stage_usd"), label="stage USD cap")
    campaign_tokens_raw = budget.get("campaign_tokens")
    if campaign_tokens_raw is None:
        # Historical 2026-08 artifacts predate the corrected campaign-level
        # budget schema.  Keep them auditable, but do not treat this legacy
        # branch as the current matched-compute contract.
        if token_cap != 1_000_000 or token_floor != 850_000 or usd_cap != Decimal("0.875"):
            raise AuditFailure(
                "legacy run manifest does not contain the historical 1M/850k/$0.875 contract"
            )
    else:
        campaign_tokens = integer(
            campaign_tokens_raw,
            label="campaign token cap",
            minimum=1,
        )
        per_selection_tokens = integer(
            budget.get("per_selection_tokens"),
            label="per-selection token cap",
            minimum=1,
        )
        campaign_usd = decimal(budget.get("campaign_usd"), label="campaign USD cap")
        per_selection_usd = decimal(
            budget.get("per_selection_usd"),
            label="per-selection USD cap",
        )
        phase1_count = integer(
            budget.get("phase1_engine_count"),
            label="Phase-1 engine count",
            minimum=1,
        )
        continuation_count = integer(
            budget.get("continuation_stage_count"),
            label="continuation stage count",
            minimum=1,
        )
        configured_selections = tuple(config.get("selections") or ())
        if len(configured_selections) != 8 or len(set(configured_selections)) != 8:
            raise AuditFailure("matched campaign must configure exactly eight unique selections")
        if campaign_tokens != 4_000_000:
            raise AuditFailure("matched campaign token cap must be exactly 4,000,000")
        if token_cap != 125_000 or token_floor != 106_250:
            raise AuditFailure("matched campaign stage contract must be 106,250-125,000 tokens")
        stage_count = phase1_count + continuation_count
        if stage_count != 4 or token_cap * stage_count != per_selection_tokens:
            raise AuditFailure("per-selection allocation must equal four 125k stage caps")
        if per_selection_tokens * len(configured_selections) != campaign_tokens:
            raise AuditFailure("selection allocations do not equal the 4M campaign cap")
        if usd_cap * stage_count != per_selection_usd:
            raise AuditFailure("per-selection USD allocation must equal its four stage caps")
        if per_selection_usd * len(configured_selections) != campaign_usd:
            raise AuditFailure("selection USD allocations do not equal the campaign USD cap")
    selections = tuple(manifest.get("initial_requested_selections") or ())
    if not selections or not all(isinstance(name, str) for name in selections):
        raise AuditFailure("run manifest initial_requested_selections is invalid")
    if len(set(selections)) != len(selections):
        raise AuditFailure("run manifest selections are duplicated")
    identity_datasets = identity.get("dataset_files")
    if not isinstance(identity_datasets, Mapping):
        raise AuditFailure("run manifest has no dataset-file identity map")
    for name in selections:
        path = _selection_dataset_path(dataset_root, name)
        relative = path.relative_to(dataset_root).as_posix()
        if identity_datasets.get(relative) != sha256_file(path):
            raise AuditFailure(f"training dataset identity mismatch for {name}: {path}")
    return (
        AuditContext(
            output_root=output_root,
            dataset_root=dataset_root,
            manifest=manifest,
            token_cap=token_cap,
            token_floor=token_floor,
            usd_cap=usd_cap,
            allow_partial=allow_partial,
            recompute_rouge=recompute_rouge,
        ),
        selections,
    )


def _completed_pairs(output_root: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    root = output_root / "checkpoints" / ".complete" / "phase1"
    if not root.is_dir():
        return pairs
    for engine_dir in root.iterdir():
        if not engine_dir.is_dir() or engine_dir.name not in ENGINES:
            continue
        for marker in engine_dir.glob("*.json"):
            selection = marker.stem
            result = output_root / "stages" / "phase1" / engine_dir.name / selection / "result.json"
            if result.is_file():
                pairs.add((selection, engine_dir.name))
    return pairs


def run_audit(
    *,
    output_root: Path,
    dataset_root: Path,
    selections: Sequence[str] = (),
    engines: Sequence[str] = (),
    allow_partial: bool = False,
    recompute_rouge: bool = False,
) -> dict[str, Any]:
    output_root = output_root.resolve()
    dataset_root = dataset_root.resolve()
    context, manifest_selections = _manifest_context(
        output_root,
        dataset_root,
        allow_partial=allow_partial,
        recompute_rouge=recompute_rouge,
    )
    requested_selections = tuple(selections) or manifest_selections
    requested_engines = tuple(engines) or ENGINES
    unknown_selections = sorted(set(requested_selections) - set(manifest_selections))
    unknown_engines = sorted(set(requested_engines) - set(ENGINES))
    if unknown_selections or unknown_engines:
        raise AuditFailure(
            f"unknown targets: selections={unknown_selections}, engines={unknown_engines}"
        )
    requested = [
        (selection, engine)
        for selection in requested_selections
        for engine in requested_engines
    ]
    if allow_partial:
        completed = _completed_pairs(output_root)
        requested = [pair for pair in requested if pair in completed]
        if not requested:
            raise AuditFailure("no completed Phase-1 stages match the requested partial target")

    stages: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for selection, engine in requested:
        try:
            stages.append(audit_stage(context, selection, engine))
        except (AuditFailure, OSError, UnicodeError) as exc:
            errors.append({"selection": selection, "engine": engine, "error": str(exc)})
    return {
        "schema_version": 1,
        "status": "pass" if not errors else "fail",
        "read_only": True,
        "allow_partial": allow_partial,
        "output_root": str(output_root),
        "dataset_root": str(dataset_root),
        "requested_stage_count": len(requested),
        "passed_stage_count": len(stages),
        "failed_stage_count": len(errors),
        "stages": stages,
        "errors": errors,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--selection", action="append", default=[])
    parser.add_argument("--engine", action="append", choices=ENGINES, default=[])
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Audit only completed matching stages; a not-yet-exported registry is allowed.",
    )
    parser.add_argument(
        "--recompute-rouge",
        action="store_true",
        help="Independently recompute stemmed ROUGE-L using rouge-score==0.1.2.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_audit(
            output_root=args.output_root,
            dataset_root=args.dataset_root,
            selections=args.selection,
            engines=args.engine,
            allow_partial=args.allow_partial,
            recompute_rouge=args.recompute_rouge,
        )
    except (AuditFailure, OSError, UnicodeError) as exc:
        report = {
            "schema_version": 1,
            "status": "fail",
            "read_only": True,
            "errors": [{"error": str(exc)}],
        }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("status") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
