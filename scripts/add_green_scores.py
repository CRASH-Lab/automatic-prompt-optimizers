#!/usr/bin/env python3
"""Add a <model>_green column to each omni Data CSV by scoring Ground truth
vs. the model's report with GREEN. Resumable via a per-file JSONL checkpoint.

Usage:
    .venv-medgemma-eval/bin/python3 scripts/add_green_scores.py \
        --green-url "$GREEN_URL"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from tqdm import tqdm

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from radiology_omni.green import BatchGreenClient  # noqa: E402

DATA_FILES = [
    "Data/omni_medgemma.csv",
    "Data/omni_qwen.csv",
    "Data/omni_ministral.csv",
    "Data/omni_gemma.csv",
    "Data/omni_llama.csv",
]


def report_column(fieldnames: list[str]) -> str:
    candidates = [c for c in fieldnames if c.endswith("_report")]
    if len(candidates) != 1:
        raise RuntimeError(f"expected exactly one *_report column, found {candidates}")
    return candidates[0]


def load_checkpoint(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    out: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[row["S.No"]] = row["green"]
    return out


def append_checkpoint(path: Path, s_no: str, green: float) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"S.No": s_no, "green": green}) + "\n")


def process_file(path: Path, green_client: BatchGreenClient) -> None:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    report_col = report_column(fieldnames)
    model = report_col[: -len("_report")]
    green_col = f"{model}_green"

    checkpoint_path = path.with_suffix(".green_checkpoint.jsonl")
    done = load_checkpoint(checkpoint_path)

    print(f"\n=== {path.name} (model={model}) ===")
    print(f"{len(done)}/{len(rows)} already scored")

    for row in tqdm(rows, desc=path.stem):
        s_no = row["S.No"]
        if s_no in done:
            continue
        reference = row["Ground truth"]
        hypothesis = row[report_col]
        try:
            score = green_client.score(reference, hypothesis)
        except Exception as exc:  # noqa: BLE001
            print(f"GREEN failed for S.No={s_no}: {exc}", file=sys.stderr, flush=True)
            continue
        append_checkpoint(checkpoint_path, s_no, score)
        done[s_no] = score

    missing = [r["S.No"] for r in rows if r["S.No"] not in done]
    if missing:
        print(f"WARNING: {len(missing)} rows still missing GREEN score: {missing[:10]}...")

    if green_col not in fieldnames:
        fieldnames = fieldnames + [green_col]
    for row in rows:
        row[green_col] = done.get(row["S.No"], "")

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)

    scored = [v for v in done.values()]
    if scored:
        print(f"Wrote {green_col}; mean GREEN = {sum(scored) / len(scored):.4f} ({len(scored)} rows)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--green-url", default=os.environ.get("GREEN_URL", ""))
    parser.add_argument("--files", nargs="+", default=DATA_FILES)
    args = parser.parse_args()

    if not args.green_url:
        raise SystemExit("GREEN_URL not set (pass --green-url or export it)")

    green_client = BatchGreenClient(base_url=args.green_url, timeout=120.0, retries=2)

    for rel_path in args.files:
        process_file(WORKSPACE_ROOT / rel_path, green_client)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
