#!/usr/bin/env python3
"""Generate one training CSV per selection from dataset_jsonl/.

Each of the 8 selections (CTH_R1..CTH_R4, CXR_R1..CXR_R4) has a 20-row
training split stored as JSONL under dataset_jsonl/<modality>/train/<radiologist>/.
This script flattens each split into a matching CSV under training_csvs/,
which is what optimizers/gepa/gepa.py, optimizers/mipro/mipro.py,
optimizers/simba/simba.py, and optimizers/textgrad/textgrad.py read from.

Usage:
    python3 scripts/build_training_csvs.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = REPO_ROOT / "dataset_jsonl"
OUTPUT_DIR = REPO_ROOT / "training_csvs"

FIELDS = ("record_id", "modality", "radiologist", "keywords", "report")


def main() -> int:
    train_files = sorted(DATASET_ROOT.glob("*/train/*/*.jsonl"))
    if not train_files:
        raise SystemExit(f"No training JSONL files found under {DATASET_ROOT}")

    OUTPUT_DIR.mkdir(exist_ok=True)

    for path in train_files:
        modality = path.parts[-4]
        radiologist = path.parent.name
        selection = f"{modality}_{radiologist}"

        rows = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rows.append({field: row[field] for field in FIELDS})

        out_path = OUTPUT_DIR / f"{selection}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{selection}: {len(rows)} rows -> {out_path.relative_to(REPO_ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
