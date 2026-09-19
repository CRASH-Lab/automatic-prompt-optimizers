#!/usr/bin/env python3
"""Generate MedGemma outputs for updated_radiology_prompts_TEXTGRAD.csv.

Calls the MedGemma endpoint for every row's Prompt with temperature=0.7,
top_p=0.9, max_tokens=512, checkpointed to a JSONL file so a rerun skips
rows already answered.

Usage:
    .venv-medgemma-eval/bin/python3 scripts/run_medgemma_textgrad_gen.py \
        --input updated_radiology_prompts_TEXTGRAD.csv \
        --output updated_radiology_prompts_TEXTGRAD_medgemma.csv \
        --medgemma-url https://azaria-overglaze-lauri.ngrok-free.dev/v1/chat/completions
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm


def call_medgemma(
    url: str,
    model: str,
    prompt: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: float,
    retries: int,
) -> str:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(
                url,
                headers={"Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": max_tokens,
                },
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
        full_prompt = f"{row['Prompt']}\n\nKeywords: {row['Keywords']}"
        output = call_medgemma(
            args.medgemma_url,
            args.medgemma_model,
            full_prompt,
            args.temperature,
            args.top_p,
            args.max_tokens,
            args.timeout,
            args.retries,
        )
        return {
            "S.No": row["S.No"],
            "Id": row["Id"],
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="updated_radiology_prompts_TEXTGRAD.csv")
    parser.add_argument("--output", default="updated_radiology_prompts_TEXTGRAD_medgemma.csv")
    parser.add_argument("--checkpoint", default="medgemma_textgrad_generation_checkpoint.jsonl")
    parser.add_argument(
        "--medgemma-url",
        default="https://azaria-overglaze-lauri.ngrok-free.dev/v1/chat/completions",
    )
    parser.add_argument("--medgemma-model", default="google/medgemma-4b-it")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N rows (smoke testing).")
    args = parser.parse_args()

    with open(args.input, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if args.limit is not None:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} rows from {args.input}")

    generations = stage_generate(rows, args)

    fieldnames = ["S.No", "Id", "Prompt", "Groundtruth", "Keywords", "MedGemma_Output"]
    with open(args.output, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "S.No": r["S.No"],
                    "Id": r["Id"],
                    "Prompt": r["Prompt"],
                    "Groundtruth": r["Groundtruth"],
                    "Keywords": r["Keywords"],
                    "MedGemma_Output": generations[r["S.No"]]["medgemma_output"],
                }
            )
    print(f"\nWrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
