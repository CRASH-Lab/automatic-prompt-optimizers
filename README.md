# Automatic Prompt Optimizers — Radiology Report Generation

This repository benchmarks automatic prompt-optimization techniques against
hand-written prompts for radiology report generation, across two imaging
modalities (CT Head / CTH and Chest X-ray / CXR) and five open-weight
generation models.

**Compared prompt sources (7):** a naive baseline prompt, a clinician
hand-written prompt, and five automatic optimizers — Omni, GEPA, MIPROv2,
SIMBA, and TextGrad.

**Generation models (5):** Qwen3.5-4B, Gemma3-4B-it, Llama3.2-3B-Instruct,
Ministral3-3B, MedGemma1.5-4B-it.

**Task:** given a short list of dictated keywords/findings, generate a
complete radiology report matching the style and structure of a reference
report.

## Repository map

| Path | What it is | Details |
|---|---|---|
| [`dataset_jsonl/`](dataset_jsonl/README.md) | Source dataset: 8 selections (CTH/CXR × R1–R4), each with a 20-example train split and a 30-example held-out test split. Generated upstream by [CRASH-Lab/medical-doc-to-markdown](https://github.com/CRASH-Lab/medical-doc-to-markdown) from raw PDF radiology reports — see its README for the full PDF→JSONL pipeline | [README](dataset_jsonl/README.md) |
| [`training_csvs/`](training_csvs/README.md) | Generated: one training CSV per selection, flattened from `dataset_jsonl/` | [README](training_csvs/README.md) |
| [`final_outputs/`](final_outputs/README.md) | The scored comparison dataset: 35 CSVs (5 models × 7 prompt methods), 240 rows each, up to 8 metrics per row | [README](final_outputs/README.md) |
| [`radiology_omni/`](radiology_omni/README.md) | Core Python package implementing the Omni prompt-optimization pipeline | [README](radiology_omni/README.md) |
| [`optimizers/`](optimizers/README.md) | Standalone entry points that run GEPA, MIPROv2, SIMBA, and TextGrad (via DSPy) against `training_csvs/`, one subfolder each | [README](optimizers/README.md) |
| [`scripts/`](scripts/README.md) | Data-prep, statistical analysis, and Omni campaign auditing tools | [README](scripts/README.md) |
| [`tests/`](tests/README.md) | Unit tests for `radiology_omni/` and the auditing scripts | [README](tests/README.md) |
| [`configs/`](configs/README.md) | JSON budget/engine configs consumed by `radiology_omni/config.py` | [README](configs/README.md) |
| `compute_analysis.md` | Compute/cost/token breakdown comparing GEPA, MIPROv2, SIMBA, and TextGrad on this task | — |

## Quickstart

```bash
# 0. Set up a venv and install everything (radiology_omni package + the
#    optimizers' and paired_stats.py's dependencies: dspy, pandas, numpy, scipy)
python3 -m venv .venv
.venv/bin/pip install -r requirements-omni-local.txt
.venv/bin/pip install -e .

# 1. Generate the per-selection training CSVs from the source JSONL
.venv/bin/python3 scripts/build_training_csvs.py

# 2. Run one of the standalone optimizers on all 8 selections
.venv/bin/python3 optimizers/gepa/gepa.py   # or mipro/mipro.py, simba/simba.py, textgrad/textgrad.py
# (add --dry-run to only load and validate data, with no model calls)

# 3. Run the test suite
.venv/bin/pytest tests/
```

Verified against a genuinely fresh install (not a borrowed/pre-populated
environment) as of the last commit: all 98 tests pass, all four
optimizers load real training data via `--dry-run`, `radiology-omni
plan` runs offline and reports the correct 8-selection budget, and
`scripts/paired_stats.py` produces real output against `final_outputs/`.

`final_outputs/` is already generated and checked in — you don't need to
regenerate it to use the comparison dataset. See its
[README](final_outputs/README.md) for the exact schema and known gaps.

## Known limitations

These are documented, not hidden — see each linked README for the full
detail:
- TextGrad has no FineRadScore/CRIMSON scores (never computed for that
  method), and its VERT scores are borrowed from a different, earlier
  generation run rather than the reports actually kept — see
  [`final_outputs/README.md`](final_outputs/README.md).
- MedGemma's Omni results are missing GREEN/Composite for 30 rows (one
  selection), backfilled from an incomplete source run.
- RadGraph-F1, FineRadScore, and CRIMSON are only meaningful for CXR
  (chest) reports; they are correctly blank for CTH rows in most methods.
- Omni's CTH_R1 prompt had a real anatomical error (instructed every
  model to write "Cerebral" instead of "Cerebellar" parenchyma under
  `POSTERIOR FOSSA`), which 143 of 150 generated reports echoed. The
  stored `Prompt` has been corrected, but the `report`/score columns for
  those 150 rows still reflect generation under the old prompt —
  regenerating them needs live model access this repo doesn't have. See
  [`final_outputs/README.md`](final_outputs/README.md).
