#!/usr/bin/env python3
"""Generate Gemini 3.6 Flash outputs for omni_final_240.csv and score them
against ground truth, producing Data/omni_gemini.csv in the same shape as
the other omni_*.csv model result files.

Two independent, resumable stages:
  1. generation: call the Gemini API for every row's Prompt, checkpointed to
     a JSONL file so a rerun skips rows already answered.
  2. scoring: load the checkpoint, compute GREEN / ROUGE-L / composite /
     RaTEScore / RadGraph F1, write the final CSV.

Usage:
    .venv-medgemma-eval/bin/python3 scripts/run_gemini_eval.py \
        --gemini-api-key "$GEMINI_API_KEY" --green-url "$GREEN_URL"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from rouge_score import rouge_scorer
from tqdm import tqdm

try:
    from loguru import logger as _loguru_logger

    _loguru_logger.remove()
    _loguru_logger.add(sys.stderr, level="WARNING")
except ImportError:
    pass

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from radiology_omni.green import BatchGreenClient  # noqa: E402

GEMINI_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    "?key={api_key}"
)

INPUT_FIELDNAMES_BASE = ["S.No", "subcategory", "Prompt", "Ground truth", "Keywords"]
EXTRA_META_COLUMNS = ["_prompt_column", "_reference_column", "_id_column", "_row_id", "id"]
REFERENCE_COLUMN_CANDIDATES = ["Ground truth", "ground_truth", "Groundtruth", "GroundTruth"]


def detect_reference_column(fieldnames: list[str]) -> str:
    for candidate in REFERENCE_COLUMN_CANDIDATES:
        if candidate in fieldnames:
            return candidate
    raise RuntimeError(
        f"no ground-truth column found (tried {REFERENCE_COLUMN_CANDIDATES}); "
        f"available columns: {fieldnames}"
    )


def call_gemini(
    api_key: str,
    model: str,
    thinking_level: str,
    prompt: str,
    timeout: float,
    retries: int,
) -> tuple[str, dict[str, int]]:
    url = GEMINI_URL_TEMPLATE.format(model=model, api_key=api_key)
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.7,
            "topP": 0.9,
            "thinkingConfig": {"thinkingLevel": thinking_level},
        },
    }
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError(f"no candidates in response: {json.dumps(data)[:300]}")
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts).strip()
            usage_meta = data.get("usageMetadata") or {}
            usage = {
                "prompt_tokens": usage_meta.get("promptTokenCount", 0),
                "output_tokens": usage_meta.get("candidatesTokenCount", 0),
                "thoughts_tokens": usage_meta.get("thoughtsTokenCount", 0),
                "total_tokens": usage_meta.get("totalTokenCount", 0),
            }
            return text, usage
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < retries:
                time.sleep(min(2.0 * (2**attempt), 15.0))
    raise RuntimeError(f"Gemini call failed after {retries + 1} attempts: {last_exc}")


def load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[row["S.No"]] = row
    return out


def append_checkpoint(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stage_generate(
    rows: list[dict[str, str]], args: argparse.Namespace
) -> dict[str, dict[str, Any]]:
    checkpoint_path = Path(args.checkpoint)
    done = load_checkpoint(checkpoint_path)
    pending = [r for r in rows if r["S.No"] not in done]
    print(f"GENERATION: {len(done)} already done, {len(pending)} pending", flush=True)

    def worker(row: dict[str, str]) -> dict[str, Any]:
        try:
            text, usage = call_gemini(
                args.gemini_api_key,
                args.gemini_model,
                args.thinking_level,
                row["Prompt"],
                args.timeout,
                args.retries,
            )
            return {
                "S.No": row["S.No"],
                "status": "ok",
                "report": text,
                "error": "",
                "usage": usage,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "S.No": row["S.No"],
                "status": "error",
                "report": "",
                "error": str(exc),
                "usage": {},
            }

    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {pool.submit(worker, row): row for row in pending}
        for future in tqdm(as_completed(futures), total=len(pending), desc="Gemini"):
            result = future.result()
            append_checkpoint(checkpoint_path, result)
            done[result["S.No"]] = result

    return done


def stage_score(
    rows: list[dict[str, str]],
    generations: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    reference_column: str,
) -> list[dict[str, Any]]:
    references = [r[reference_column] for r in rows]
    hypotheses = [generations[r["S.No"]].get("report", "") or "" for r in rows]

    print("Scoring ROUGE-L...", flush=True)
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = [
        rouge.score(ref, hyp)["rougeL"].fmeasure if hyp else 0.0
        for ref, hyp in zip(references, hypotheses)
    ]

    print("Scoring GREEN...", flush=True)
    green_client = BatchGreenClient(base_url=args.green_url, timeout=120.0, retries=2)
    green_scores: list[float] = []
    for ref, hyp in tqdm(list(zip(references, hypotheses)), desc="GREEN"):
        if not hyp:
            green_scores.append(0.0)
            continue
        try:
            green_scores.append(green_client.score(ref, hyp))
        except Exception as exc:  # noqa: BLE001
            print(f"GREEN failed: {exc}", file=sys.stderr, flush=True)
            green_scores.append(0.0)

    print("Scoring RaTEScore (loading model)...", flush=True)
    from RaTEScore import RaTEScore

    rate_scorer = RaTEScore(use_gpu=args.use_gpu)
    safe_hyps = [h if h else " " for h in hypotheses]
    rate_scores = rate_scorer.compute_score(safe_hyps, references)

    print("Scoring RadGraph F1 (loading model)...", flush=True)
    from radgraph import F1RadGraph

    f1radgraph = F1RadGraph(reward_level="partial")
    _, radgraph_scores, _, _ = f1radgraph(hyps=safe_hyps, refs=references)

    prefix = args.model_prefix
    results = []
    for i, r in enumerate(rows):
        gen = generations[r["S.No"]]
        hyp = hypotheses[i]
        ref = r[reference_column]
        results.append(
            {
                "S.No": r["S.No"],
                "subcategory": r["subcategory"],
                "Prompt": r["Prompt"],
                "Ground truth": ref,
                "Keywords": r["Keywords"],
                "_prompt_column": "Prompt",
                "_reference_column": reference_column,
                "_id_column": "S.No",
                "_row_id": r["S.No"],
                "id": r["S.No"],
                f"{prefix}_report": hyp,
                f"{prefix}_status": gen.get("status", ""),
                f"{prefix}_error": gen.get("error", ""),
                f"{prefix}_exact_match": int(hyp.strip() == ref.strip()),
                f"{prefix}_rougeL": rouge_scores[i],
                f"{prefix}_radgraph_f1": radgraph_scores[i],
                f"{prefix}_ratescore": rate_scores[i],
                f"{prefix}_green": green_scores[i],
                f"{prefix}_composite": (rouge_scores[i] + green_scores[i]) / 2,
                f"{prefix}_prompt_tokens": gen.get("usage", {}).get("prompt_tokens", 0),
                f"{prefix}_output_tokens": gen.get("usage", {}).get("output_tokens", 0),
                f"{prefix}_thoughts_tokens": gen.get("usage", {}).get("thoughts_tokens", 0),
                f"{prefix}_total_tokens": gen.get("usage", {}).get("total_tokens", 0),
            }
        )
    return results


def update_usage_ledger(
    ledger_path: Path,
    *,
    model: str,
    thinking_level: str,
    input_file: str,
    results: list[dict[str, Any]],
    prefix: str,
) -> dict[str, Any]:
    prompt_tokens = sum(r[f"{prefix}_prompt_tokens"] for r in results)
    output_tokens = sum(r[f"{prefix}_output_tokens"] for r in results)
    thoughts_tokens = sum(r[f"{prefix}_thoughts_tokens"] for r in results)
    total_tokens = sum(r[f"{prefix}_total_tokens"] for r in results)

    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model,
        "thinking_level": thinking_level,
        "input_file": input_file,
        "rows": len(results),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "thoughts_tokens": thoughts_tokens,
        "total_tokens": total_tokens,
    }

    ledger: list[dict[str, Any]] = []
    if ledger_path.is_file():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger.append(record)
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return record


def print_summary(results: list[dict[str, Any]], prefix: str) -> None:
    metrics = [
        f"{prefix}_green",
        f"{prefix}_rougeL",
        f"{prefix}_composite",
        f"{prefix}_ratescore",
        f"{prefix}_radgraph_f1",
    ]
    print("\n=== Mean scores ===")
    for m in metrics:
        values = [r[m] for r in results if r[m] is not None]
        mean = sum(values) / len(values) if values else float("nan")
        print(f"{m}: {mean:.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="omni_final_240.csv")
    parser.add_argument("--output", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--gemini-model", default="gemini-3.6-flash")
    parser.add_argument(
        "--thinking-level",
        default="MINIMAL",
        choices=["MINIMAL", "LOW", "MEDIUM", "HIGH"],
    )
    parser.add_argument(
        "--model-prefix",
        default=None,
        help="CSV column prefix; defaults to '<gemini-model>-<thinking-level lowercased>'.",
    )
    parser.add_argument("--gemini-api-key", default=os.environ.get("GEMINI_API_KEY", ""))
    parser.add_argument("--green-url", default=os.environ.get("GREEN_URL", ""))
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--usage-ledger", default="Data/gemini_usage_ledger.json")
    args = parser.parse_args()

    if args.model_prefix is None:
        args.model_prefix = f"{args.gemini_model}-{args.thinking_level.lower()}"
    input_stem = Path(args.input).stem
    safe_prefix = args.model_prefix.replace(".", "_")
    if args.output is None:
        args.output = f"Data/{input_stem}_{safe_prefix}.csv"
    if args.checkpoint is None:
        args.checkpoint = f"Data/{input_stem}_{safe_prefix}_generation_checkpoint.jsonl"

    if not args.gemini_api_key:
        raise SystemExit("GEMINI_API_KEY not set (pass --gemini-api-key or export it)")
    if not args.green_url:
        raise SystemExit("GREEN_URL not set (pass --green-url or export it)")

    with open(args.input, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if args.limit is not None:
        rows = rows[: args.limit]
    reference_column = detect_reference_column(list(rows[0].keys()))
    print(f"Loaded {len(rows)} rows from {args.input} (reference column: {reference_column})")

    generations = load_checkpoint(Path(args.checkpoint))
    if not args.score_only:
        generations = stage_generate(rows, args)
    else:
        missing = [r["S.No"] for r in rows if r["S.No"] not in generations]
        if missing:
            raise SystemExit(f"--score-only but checkpoint is missing rows: {missing[:10]}...")

    if args.generate_only:
        print("Generation complete; skipping scoring (--generate-only).")
        return 0

    results = stage_score(rows, generations, args, reference_column)

    fieldnames = list(results[0].keys())
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nWrote {len(results)} rows to {args.output}")

    print_summary(results, args.model_prefix)

    record = update_usage_ledger(
        Path(args.usage_ledger),
        model=args.gemini_model,
        thinking_level=args.thinking_level,
        input_file=args.input,
        results=results,
        prefix=args.model_prefix,
    )
    print(f"\n=== Token usage (this run) ===")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
