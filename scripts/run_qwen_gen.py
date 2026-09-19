#!/usr/bin/env python3
"""Generate qwen3.5:4b outputs for a radiology prompts CSV via the /generate
endpoint (Ollama-backed FastAPI proxy, not OpenAI-style chat/completions).

Sampling params (temperature=0.7, top_p=0.9, num_predict=512) are hardcoded
server-side in the proxy, so the client only sends {prompt, model}.

Checkpointed to a JSONL file so a rerun skips rows already answered.

Usage:
    .venv-medgemma-eval/bin/python3 scripts/run_qwen_gen.py \
        --input updated_radiology_prompts_TEXTGRAD_eval240.csv \
        --output updated_radiology_prompts_TEXTGRAD_qwen_eval240.csv \
        --id-field S.No --prompt-field Prompt --keywords-field Keywords \
        --checkpoint qwen_textgrad_generation_checkpoint.jsonl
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


def call_qwen(url: str, model: str, prompt: str, timeout: float, retries: int) -> str:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(
                url,
                headers={"Content-Type": "application/json"},
                json={"prompt": prompt, "model": model},
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "").strip()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < retries:
                time.sleep(min(2.0 * (2**attempt), 15.0))
    raise RuntimeError(f"Qwen call failed after {retries + 1} attempts: {last_exc}")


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
            out[row["_id"]] = row
    return out


def append_checkpoint(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stage_generate(rows: list[dict[str, str]], args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    checkpoint_path = Path(args.checkpoint)
    done = load_checkpoint(checkpoint_path)
    pending = [r for r in rows if r[args.id_field] not in done]
    print(f"GENERATION: {len(done)} already done, {len(pending)} pending", flush=True)

    def worker(row: dict[str, str]) -> dict[str, Any]:
        prompt = row[args.prompt_field]
        if args.keywords_field:
            prompt = f"{prompt}\n\nKeywords: {row[args.keywords_field]}"
        output = call_qwen(args.qwen_url, args.qwen_model, prompt, args.timeout, args.retries)
        return {"_id": row[args.id_field], "qwen_output": output}

    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {pool.submit(worker, row): row for row in pending}
        for future in tqdm(as_completed(futures), total=len(pending), desc="Qwen"):
            row = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"FAILED id={row[args.id_field]}: {exc}", file=sys.stderr, flush=True)
                continue
            append_checkpoint(checkpoint_path, result)
            done[result["_id"]] = result

    missing = [r[args.id_field] for r in rows if r[args.id_field] not in done]
    if missing:
        raise RuntimeError(f"{len(missing)} rows still missing Qwen output: {missing[:10]}...")
    return done


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--id-field", default="S.No")
    parser.add_argument("--prompt-field", default="Prompt")
    parser.add_argument("--keywords-field", default="", help="If set, appended to the prompt as 'Keywords: ...'.")
    parser.add_argument("--qwen-url", default="https://azaria-overglaze-lauri.ngrok-free.dev/generate")
    parser.add_argument("--qwen-model", default="qwen3.5:4b")
    parser.add_argument("--output-column", default="Qwen_Output")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    with open(args.input, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if args.limit is not None:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} rows from {args.input}")

    generations = stage_generate(rows, args)

    fieldnames = list(rows[0].keys()) + [args.output_column]
    with open(args.output, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        for r in rows:
            out_row = dict(r)
            out_row[args.output_column] = generations[r[args.id_field]]["qwen_output"]
            writer.writerow(out_row)
    print(f"\nWrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
