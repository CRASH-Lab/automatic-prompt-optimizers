from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.audit_phase1_candidates import ENGINES, run_audit


SELECTION = "CTH_R1"
CANDIDATE = "A complete radiology prompt"
BEST_SCORE = 0.5


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _full_info(record_ids: list[str], score: float = BEST_SCORE) -> dict[str, object]:
    return {
        "formula": "mean_i(ROUGE_L_F1_i)",
        "mean_rouge_l_f1": score,
        "num_examples": len(record_ids),
        "full_selection": True,
        "per_example_scores": {record_id: score for record_id in record_ids},
    }


def _fixture(tmp_path: Path, engine: str) -> tuple[Path, Path, Path]:
    output_root = tmp_path / "output"
    dataset_root = tmp_path / "dataset_jsonl"
    dataset_path = dataset_root / "CTH" / "train" / "R1" / "R1_train.jsonl"
    record_ids = [f"cth_train_r1_{index:06d}" for index in range(1, 21)]
    dataset_rows = [
        {
            "record_id": record_id,
            "modality": "CTH",
            "radiologist": "R1",
            "keywords": f"keywords {index}",
            "report": f"reference report {index}",
        }
        for index, record_id in enumerate(record_ids, start=1)
    ]
    _append_jsonl(dataset_path, dataset_rows)
    relative_dataset = "CTH/train/R1/R1_train.jsonl"
    identity = {
        "dataset_files": {
            relative_dataset: hashlib.sha256(dataset_path.read_bytes()).hexdigest()
        }
    }
    identity_sha = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        "identity": identity,
        "identity_sha256": identity_sha,
        "initial_requested_selections": [SELECTION],
        "config": {
            "optimization_metric_name": "mean_rouge_l_f1",
            "engines": list(ENGINES),
            "budget": {
                "per_engine_stage_tokens": 1_000_000,
                "minimum_stage_tokens": 850_000,
                "per_engine_stage_usd": 0.875,
            },
        },
    }
    _write_json(output_root / "run_manifest.json", manifest)

    stage_dir = output_root / "stages" / "phase1" / engine / SELECTION
    ledger = {
        "token_limit": 1_000_000,
        "cost_limit_usd": "0.875",
        "used_tokens": 900_000,
        "used_cost_usd": "0.4",
        "reservations": [],
    }
    stage_audit = {
        "schema_version": 1,
        "phase": "phase1",
        "engine": engine,
        "selection": SELECTION,
        "used_or_conservatively_reserved_tokens": 900_000,
        "minimum_stage_tokens": 850_000,
        "token_cap": 1_000_000,
        "used_or_conservatively_reserved_usd": "0.4",
        "usd_cap": "0.875",
        "within_budget": True,
        "within_required_token_band": True,
    }
    digest = hashlib.sha256(CANDIDATE.encode("utf-8")).hexdigest()
    seed_digest = hashlib.sha256(
        (
            "You are a seasoned radiology reporting assistant.\n"
            "Generate a clean radiology report for the given modality using the keywords. "
            "Return only the final report."
        ).encode("utf-8")
    ).hexdigest()
    result = {
        "schema_version": 1,
        "phase": "phase1",
        "engine": engine,
        "selection": SELECTION,
        "seed_candidate_sha256": seed_digest,
        "best_candidate": CANDIDATE,
        "best_score": BEST_SCORE,
        "metadata": {"total_evals": 20},
        "evaluator_example_calls": 20,
        "ledger": ledger,
        "stage_audit": stage_audit,
    }
    _write_json(stage_dir / "ledger.json", ledger)
    _write_json(stage_dir / "stage_audit.json", stage_audit)
    _write_json(stage_dir / "result.json", result)
    _write_json(
        output_root
        / "checkpoints"
        / ".complete"
        / "phase1"
        / engine
        / f"{SELECTION}.json",
        {
            "stage": f"phase1/{engine}/{SELECTION}",
            "metadata": {
                "best_score": BEST_SCORE,
                "used_tokens": 900_000,
                "minimum_stage_tokens": 850_000,
                "token_limit": 1_000_000,
                "completion_guard_version": 1,
                "seed_candidate_sha256": seed_digest,
            },
        },
    )
    evaluation_rows = [
        {
            "metric_mode": "rouge_l_f1",
            "selection": SELECTION,
            "record_id": row["record_id"],
            "candidate": CANDIDATE,
            "candidate_sha256": digest,
            "report": f"generated report {index}",
            "reference": row["report"],
            "scores": {"rouge_l_f1": BEST_SCORE},
            "error": None,
        }
        for index, row in enumerate(dataset_rows, start=1)
    ]
    _append_jsonl(stage_dir / "evaluation_examples.jsonl", evaluation_rows)

    workdir = stage_dir / "engine_state"
    info = _full_info(record_ids)
    if engine == "gepa":
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / "gepa_state.bin").write_bytes(b"audited-state-placeholder")
    elif engine == "autoresearch":
        _write_json(
            workdir / "state.json",
            {
                "best_candidate": CANDIDATE,
                "best_score": BEST_SCORE,
                "evaluated": {
                    digest: {
                        "candidate": CANDIDATE,
                        "score": BEST_SCORE,
                        "info": info,
                    }
                },
            },
        )
        (workdir / "best_candidate.txt").write_text(CANDIDATE + "\n", encoding="utf-8")
        _append_jsonl(
            workdir / "evaluations.jsonl",
            [
                {
                    "kind": "proposal",
                    "candidate_sha256": digest,
                    "candidate": CANDIDATE,
                    "score": BEST_SCORE,
                    "info": info,
                }
            ],
        )
    else:
        candidate_path = workdir / "agents" / "candidate.txt"
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        candidate_path.write_text(CANDIDATE + "\n", encoding="utf-8")
        _write_json(
            workdir / "state" / "frontier.json",
            {
                "best_candidate": CANDIDATE,
                "best_score": BEST_SCORE,
                "best_candidate_path": "agents/candidate.txt",
            },
        )
        _append_jsonl(
            workdir / "eval_traces.jsonl",
            [
                {
                    "kind": "proposal",
                    "candidate_sha256": digest,
                    "candidate": CANDIDATE,
                    "score": BEST_SCORE,
                    "info": info,
                }
            ],
        )
    return output_root, dataset_root, stage_dir


@pytest.mark.parametrize("engine", ENGINES)
def test_partial_audit_accepts_each_fully_proven_engine_stage(tmp_path, engine) -> None:
    output_root, dataset_root, _stage_dir = _fixture(tmp_path, engine)
    before = {path.relative_to(output_root) for path in output_root.rglob("*")}

    report = run_audit(
        output_root=output_root,
        dataset_root=dataset_root,
        selections=[SELECTION],
        engines=[engine],
        allow_partial=True,
    )

    after = {path.relative_to(output_root) for path in output_root.rglob("*")}
    assert report["status"] == "pass"
    assert report["passed_stage_count"] == 1
    assert report["stages"][0]["matching_best_episodes"] == 1
    assert report["stages"][0]["candidate_registry_verified"] is False
    assert before == after


def test_audit_ignores_reconstructed_ledger_created_at_timestamp(tmp_path) -> None:
    output_root, dataset_root, stage_dir = _fixture(tmp_path, "gepa")
    ledger_path = stage_dir / "ledger.json"
    result_path = stage_dir / "result.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    ledger["created_at"] = "2026-08-03T11:57:18.533176+05:30"
    result["ledger"]["created_at"] = "2026-08-03T11:57:19.022927+05:30"
    _write_json(ledger_path, ledger)
    _write_json(result_path, result)

    report = run_audit(
        output_root=output_root,
        dataset_root=dataset_root,
        selections=[SELECTION],
        engines=["gepa"],
        allow_partial=True,
    )

    assert report["status"] == "pass"


def test_audit_finds_full_pass_after_same_candidate_minibatch(tmp_path) -> None:
    output_root, dataset_root, stage_dir = _fixture(tmp_path, "gepa")
    evaluation_path = stage_dir / "evaluation_examples.jsonl"
    rows = [
        json.loads(line)
        for line in evaluation_path.read_text(encoding="utf-8").splitlines()
    ]
    minibatch = [rows[19], rows[10], rows[2]]
    _append_jsonl(evaluation_path, minibatch + rows)

    report = run_audit(
        output_root=output_root,
        dataset_root=dataset_root,
        selections=[SELECTION],
        engines=["gepa"],
        allow_partial=True,
    )

    assert report["status"] == "pass"
    assert report["stages"][0]["matching_best_episodes"] == 1


def test_autoresearch_accepts_later_same_candidate_cache_score(tmp_path) -> None:
    output_root, dataset_root, stage_dir = _fixture(tmp_path, "autoresearch")
    state_path = stage_dir / "engine_state" / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(CANDIDATE.encode("utf-8")).hexdigest()
    state["evaluated"][digest]["score"] = 0.4
    state["evaluated"][digest]["info"]["mean_rouge_l_f1"] = 0.4
    state["evaluated"][digest]["info"]["per_example_scores"] = {
        record_id: 0.4
        for record_id in state["evaluated"][digest]["info"]["per_example_scores"]
    }
    _write_json(state_path, state)

    report = run_audit(
        output_root=output_root,
        dataset_root=dataset_root,
        selections=[SELECTION],
        engines=["autoresearch"],
        allow_partial=True,
    )

    assert report["status"] == "pass"


def test_audit_fails_when_best_candidate_has_only_19_of_20_records(tmp_path) -> None:
    output_root, dataset_root, stage_dir = _fixture(tmp_path, "autoresearch")
    rows = (stage_dir / "evaluation_examples.jsonl").read_text(encoding="utf-8").splitlines()
    (stage_dir / "evaluation_examples.jsonl").write_text(
        "\n".join(rows[:-1]) + "\n",
        encoding="utf-8",
    )

    report = run_audit(
        output_root=output_root,
        dataset_root=dataset_root,
        selections=[SELECTION],
        engines=["autoresearch"],
        allow_partial=True,
    )

    assert report["status"] == "fail"
    assert "lacks a complete 20-record evaluation" in report["errors"][0]["error"]


def test_audit_fails_when_autoresearch_best_is_subset_only(tmp_path) -> None:
    output_root, dataset_root, stage_dir = _fixture(tmp_path, "autoresearch")
    state_path = stage_dir / "engine_state" / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(CANDIDATE.encode("utf-8")).hexdigest()
    state["evaluated"][digest]["info"]["full_selection"] = False
    _write_json(state_path, state)

    report = run_audit(
        output_root=output_root,
        dataset_root=dataset_root,
        selections=[SELECTION],
        engines=["autoresearch"],
        allow_partial=True,
    )

    assert report["status"] == "fail"
    assert "not marked as a full-selection evaluation" in report["errors"][0]["error"]


def test_strict_audit_detects_exported_prompt_tampering(tmp_path) -> None:
    output_root, dataset_root, _stage_dir = _fixture(tmp_path, "autoresearch")
    digest = hashlib.sha256(CANDIDATE.encode("utf-8")).hexdigest()
    target = output_root / "phase1_candidates" / SELECTION
    prompt_path = target / f"optimized_autoresearch_prompt_{SELECTION}.txt"
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text("tampered prompt\n", encoding="utf-8")
    _write_json(
        target / "candidate_registry.json",
        {
            "schema_version": 2,
            "selection": SELECTION,
            "optimization_metric": "mean_rouge_l_f1",
            "selection_status": "pending_matched_composite_rerank",
            "candidates": {
                engine: (
                    {
                        "candidate_sha256": digest,
                        "optimization_score": BEST_SCORE,
                        "optimization_metric": "mean_rouge_l_f1",
                        "prompt_path": prompt_path.relative_to(output_root).as_posix(),
                        "stage_result_path": (
                            Path("stages") / "phase1" / engine / SELECTION / "result.json"
                        ).as_posix(),
                    }
                )
                for engine in ENGINES
            },
        },
    )

    report = run_audit(
        output_root=output_root,
        dataset_root=dataset_root,
        selections=[SELECTION],
        engines=["autoresearch"],
        allow_partial=False,
    )

    assert report["status"] == "fail"
    assert "exported prompt bytes differ" in report["errors"][0]["error"]
