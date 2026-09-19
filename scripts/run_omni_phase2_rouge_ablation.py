#!/usr/bin/env python3
"""Run a clearly labeled ROUGE-only Phase-2 Omni ablation.

This entry point is intentionally separate from the registered Omni Phase-2
path.  It selects the Phase-1 candidate with the largest recorded mean
ROUGE-L F1, never invents a GREEN score or composite decision, and exports its
result under ``rouge_only_ablation`` rather than ``omni_4m_outputs``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from radiology_omni.checkpoint import atomic_write_json  # noqa: E402
from radiology_omni.config import DEFAULT_SELECTIONS, PipelineConfig  # noqa: E402
from radiology_omni.data import load_training_selections  # noqa: E402
from radiology_omni.engines.openrouter_agent import atomic_write_text  # noqa: E402
from radiology_omni.runner import ENGINE_ORDER, OmniRunner  # noqa: E402


POLICY = "argmax_engine(mean_i(ROUGE_L_F1_i))"
METHOD = "omni_rouge_only_ablation"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _read_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object: {path}")
    return payload


def _load_config(path: Path) -> PipelineConfig:
    return PipelineConfig.from_dict(_read_object(path))


def _verified_rouge_winner(
    phase1_root: Path,
    selection: str,
) -> tuple[str, str, dict[str, float], dict[str, str], Path]:
    registry_path = (
        phase1_root / "phase1_candidates" / selection / "candidate_registry.json"
    )
    registry = _read_object(registry_path)
    if registry.get("selection") != selection:
        raise RuntimeError(f"Phase-1 registry selection mismatch: {registry_path}")
    if registry.get("optimization_metric") != "mean_rouge_l_f1":
        raise RuntimeError(f"Phase-1 registry is not ROUGE-L optimized: {registry_path}")
    candidates = registry.get("candidates")
    if not isinstance(candidates, Mapping) or set(candidates) != set(ENGINE_ORDER):
        raise RuntimeError(f"Phase-1 registry must contain exactly {ENGINE_ORDER}: {registry_path}")

    scores: dict[str, float] = {}
    digests: dict[str, str] = {}
    prompts: dict[str, str] = {}
    for engine in ENGINE_ORDER:
        row = candidates[engine]
        if not isinstance(row, Mapping):
            raise RuntimeError(f"Malformed Phase-1 registry row for {engine}")
        if row.get("optimization_metric") != "mean_rouge_l_f1":
            raise RuntimeError(f"Unexpected optimization metric for {engine}")
        prompt_path = phase1_root / str(row.get("prompt_path", ""))
        if not prompt_path.is_file():
            raise RuntimeError(f"Missing Phase-1 prompt: {prompt_path}")
        prompt = prompt_path.read_text(encoding="utf-8").strip()
        digest = _sha256_bytes(prompt.encode("utf-8"))
        if digest != row.get("candidate_sha256"):
            raise RuntimeError(f"Phase-1 prompt digest mismatch for {engine}: {prompt_path}")
        result_path = phase1_root / str(row.get("stage_result_path", ""))
        result = _read_object(result_path)
        if result.get("best_candidate", "").strip() != prompt:
            raise RuntimeError(f"Phase-1 result/prompt mismatch for {engine}")
        score = float(row["optimization_score"])
        if score != float(result["best_score"]):
            raise RuntimeError(f"Phase-1 result/score mismatch for {engine}")
        scores[engine] = score
        digests[engine] = digest
        prompts[engine] = prompt

    winner = max(ENGINE_ORDER, key=lambda engine: scores[engine])
    return winner, prompts[winner], scores, digests, registry_path


def _manifest_identity(
    *,
    phase1_root: Path,
    config_path: Path,
    registry_path: Path,
    selection: str,
    winner: str,
    scores: Mapping[str, float],
    digests: Mapping[str, str],
) -> dict[str, Any]:
    source_manifest = phase1_root / "run_manifest.json"
    if not source_manifest.is_file():
        raise RuntimeError(f"Missing Phase-1 run manifest: {source_manifest}")
    return {
        "schema_version": 1,
        "method": METHOD,
        "green_used": False,
        "official_omni_result": False,
        "selection": selection,
        "selection_policy": POLICY,
        "winner": winner,
        "phase1_optimization_scores": dict(scores),
        "phase1_candidate_sha256s": dict(digests),
        "source_phase1_root": str(phase1_root),
        "source_phase1_manifest_sha256": _sha256_file(source_manifest),
        "source_candidate_registry_sha256": _sha256_file(registry_path),
        "config_path": str(config_path),
        "config_sha256": _sha256_file(config_path),
        "runner_sha256": _sha256_file(WORKSPACE_ROOT / "radiology_omni" / "runner.py"),
        "entrypoint_sha256": _sha256_file(Path(__file__).resolve()),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--selection", choices=DEFAULT_SELECTIONS, required=True)
    parser.add_argument("--confirm-paid-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.confirm_paid_run:
        raise SystemExit("Refusing paid execution without --confirm-paid-run")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set")

    phase1_root = args.phase1_root.resolve()
    output_root = args.output_root.resolve()
    dataset_root = args.dataset_root.resolve()
    config_path = args.config.resolve()
    config = _load_config(config_path)
    winner, seed_prompt, scores, digests, registry_path = _verified_rouge_winner(
        phase1_root,
        args.selection,
    )
    identity = _manifest_identity(
        phase1_root=phase1_root,
        config_path=config_path,
        registry_path=registry_path,
        selection=args.selection,
        winner=winner,
        scores=scores,
        digests=digests,
    )
    manifest_path = output_root / "rouge_only_ablation_manifest.json"
    if manifest_path.is_file():
        if _read_object(manifest_path) != identity:
            raise RuntimeError(f"Ablation manifest identity mismatch: {manifest_path}")
    else:
        atomic_write_json(manifest_path, identity)

    selections = load_training_selections(dataset_root)
    runner = OmniRunner(
        workspace_root=WORKSPACE_ROOT,
        dataset_root=dataset_root,
        output_root=output_root,
        config=config,
        resume=True,
        phase1_parallel=False,
    )
    preflight = runner.client.preflight()
    print(
        f"ROUGE_ABLATION_PHASE2_START selection={args.selection} winner={winner} "
        f"score={scores[winner]:.12g}",
        flush=True,
    )
    result = runner._run_stage(
        phase="phase2",
        engine=winner,
        selection=selections[args.selection],
        seed_candidate=seed_prompt,
    )

    target = output_root / "rouge_only_ablation" / args.selection
    prompt_path = target / f"optimized_omni_rouge_prompt_{args.selection}.txt"
    atomic_write_text(prompt_path, result.best_candidate.strip() + "\n")
    stage_result_path = (
        output_root / "stages" / "phase2" / winner / args.selection / "result.json"
    )
    stage_result = _read_object(stage_result_path)
    summary = {
        **identity,
        "provider_preflight": preflight,
        "phase2_seed_sha256": digests[winner],
        "phase2_final_prompt_sha256": _sha256_bytes(
            result.best_candidate.strip().encode("utf-8")
        ),
        "phase2_final_optimization_score": result.best_score,
        "phase2_stage_result": str(stage_result_path),
        "phase2_ledger": stage_result["ledger"],
        "output_prompt": str(prompt_path),
    }
    atomic_write_json(output_root / "rouge_only_ablation_result.json", summary)
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
