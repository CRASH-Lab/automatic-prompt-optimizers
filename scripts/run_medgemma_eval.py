#!/usr/bin/env python3
"""Generate MedGemma outputs for omni_final_240.csv and score them against
ground truth on ROUGE-L, GREEN, RaTEScore, and RadGraph F1.

Two independent, resumable stages:
  1. generation: call the MedGemma endpoint for every row's Prompt, checkpointed
     to a JSONL file so a rerun skips rows already answered.
  2. scoring: load the checkpoint, compute all four metrics, write the final CSV.

Usage:
    .venv-medgemma-eval/bin/python3 scripts/run_medgemma_eval.py \
        --input omni_final_240.csv \
        --output omni_final_240_medgemma_eval.csv \
        --medgemma-url https://twelve-stitch-reconvene.ngrok-free.dev/v1/chat/completions \
        --green-url "$GREEN_URL"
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


def call_medgemma(url: str, model: str, prompt: str, timeout: float, retries: int) -> str:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(
                url,
                headers={"Content-Type": "application/json"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}]},
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < retries:
                time.sleep(min(2.0 * (2**attempt), 15.0))
    raise RuntimeError(f"MedGemma call failed after {retries + 1} attempts: {last_exc}")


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


def stage_generate(rows: list[dict[str, str]], args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    checkpoint_path = Path(args.checkpoint)
    done = load_checkpoint(checkpoint_path)
    pending = [r for r in rows if r["S.No"] not in done]
    print(f"GENERATION: {len(done)} already done, {len(pending)} pending", flush=True)

    def worker(row: dict[str, str]) -> dict[str, Any]:
        output = call_medgemma(
            args.medgemma_url, args.medgemma_model, row["Prompt"], args.timeout, args.retries
        )
        return {
            "S.No": row["S.No"],
            "subcategory": row["subcategory"],
            "medgemma_output": output,
        }

    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {pool.submit(worker, row): row for row in pending}
        for future in tqdm(as_completed(futures), total=len(pending), desc="MedGemma"):
            row = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"FAILED S.No={row['S.No']}: {exc}", file=sys.stderr, flush=True)
                continue
            append_checkpoint(checkpoint_path, result)
            done[result["S.No"]] = result

    missing = [r["S.No"] for r in rows if r["S.No"] not in done]
    if missing:
        raise RuntimeError(f"{len(missing)} rows still missing MedGemma output: {missing[:10]}...")
    return done


def stage_score(
    rows: list[dict[str, str]], generations: dict[str, dict[str, Any]], args: argparse.Namespace
) -> list[dict[str, Any]]:
    references = [r["Ground truth"] for r in rows]
    hypotheses = [generations[r["S.No"]]["medgemma_output"] for r in rows]

    print("Scoring ROUGE-L...", flush=True)
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = [
        rouge.score(ref, hyp)["rougeL"].fmeasure for ref, hyp in zip(references, hypotheses)
    ]

    print("Scoring GREEN...", flush=True)
    green_client = BatchGreenClient(base_url=args.green_url, timeout=120.0, retries=2)
    green_scores: list[float | None] = []
    for ref, hyp in tqdm(list(zip(references, hypotheses)), desc="GREEN"):
        try:
            green_scores.append(green_client.score(ref, hyp))
        except Exception as exc:  # noqa: BLE001
            print(f"GREEN failed: {exc}", file=sys.stderr, flush=True)
            green_scores.append(None)

    print("Scoring RaTEScore (loading model)...", flush=True)
    from RaTEScore import RaTEScore

    rate_scorer = RaTEScore(use_gpu=args.use_gpu)
    rate_scores = rate_scorer.compute_score(hypotheses, references)

    print("Scoring RadGraph F1 (loading model)...", flush=True)
    from radgraph import F1RadGraph

    f1radgraph = F1RadGraph(reward_level="partial")
    _, radgraph_scores, _, _ = f1radgraph(hyps=hypotheses, refs=references)

    results = []
    for i, r in enumerate(rows):
        results.append(
            {
                "S.No": r["S.No"],
                "subcategory": r["subcategory"],
                "Prompt": r["Prompt"],
                "Keywords": r["Keywords"],
                "Ground truth": r["Ground truth"],
                "MedGemma Output": hypotheses[i],
                "ROUGE_L_F1": rouge_scores[i],
                "GREEN": green_scores[i],
                "RaTEScore": rate_scores[i],
                "RadGraph_F1": radgraph_scores[i],
            }
        )
    return results


def print_summary(results: list[dict[str, Any]]) -> None:
    from collections import defaultdict

    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_sub[r["subcategory"]].append(r)

    metrics = ["ROUGE_L_F1", "GREEN", "RaTEScore", "RadGraph_F1"]
    print("\n=== Mean scores by subcategory ===")
    header = f"{'subcategory':10s}" + "".join(f"{m:>14s}" for m in metrics)
    print(header)
    for sub in sorted(by_sub):
        rows = by_sub[sub]
        line = f"{sub:10s}"
        for m in metrics:
            values = [r[m] for r in rows if r[m] is not None]
            mean = sum(values) / len(values) if values else float("nan")
            line += f"{mean:14.4f}"
        print(line)

    line = f"{'ALL':10s}"
    for m in metrics:
        values = [r[m] for r in results if r[m] is not None]
        mean = sum(values) / len(values) if values else float("nan")
        line += f"{mean:14.4f}"
    print(line)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="omni_final_240.csv")
    parser.add_argument("--output", default="omni_final_240_medgemma_eval.csv")
    parser.add_argument("--checkpoint", default="medgemma_generation_checkpoint.jsonl")
    parser.add_argument(
        "--medgemma-url",
        default="https://twelve-stitch-reconvene.ngrok-free.dev/v1/chat/completions",
    )
    parser.add_argument("--medgemma-model", default="google/medgemma-4b-it")
    parser.add_argument("--green-url", default=os.environ.get("GREEN_URL", ""))
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N rows (smoke testing).")
    args = parser.parse_args()

    if not args.green_url:
        raise SystemExit("GREEN_URL not set (pass --green-url or export it)")

    with open(args.input, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if args.limit is not None:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} rows from {args.input}")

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

    results = stage_score(rows, generations, args)

    fieldnames = list(results[0].keys())
    with open(args.output, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nWrote {len(results)} rows to {args.output}")

    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
