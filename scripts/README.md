# scripts/

Reusable tools, grouped by what they're for.

## Core

| Script | Purpose |
|---|---|
| `build_training_csvs.py` | Generates `training_csvs/` from `dataset_jsonl/`. Run this first if `training_csvs/` is missing. |
| `paired_stats.py` | Paired Omni-vs-clinician composite comparison per modality: Wilcoxon signed-rank test, sign check, percentile bootstrap CI on the mean delta. The core statistical analysis tool for `final_outputs/`. |

## Omni campaign infrastructure

These support running/auditing the multi-stage Omni optimization
(`radiology_omni/runner.py`) across selections with a shared token budget.
Useful if you're re-running or extending the Omni campaign; not needed to
just use `final_outputs/`.

| Script | Purpose |
|---|---|
| `audit_phase1_candidates.py` | Read-only, fail-closed audit of completed Omni Phase-1 stages |
| `audit_phase2_campaign.py` | Validates completed Omni Phase-2 artifacts without touching live ledgers |
| `rerank_phase1_composite.py` | Fresh matched GREEN/ROUGE reranking for saved Phase-1 prompts |
| `report_omni_campaign_stats.py` | Compact, reproducible token/cost/call usage tables for a completed campaign |
| `migrate_omni_run_identity.py` | Records a validated implementation-only migration for resumable runs |
| `run_omni_phase2_selection.py` | Runs one verified Phase-2 selection with a live-price preflight |
| `run_omni_phase2_rouge_ablation.py` | Runs a ROUGE-only Phase-2 ablation |
| `run_omni_hybrid_local.sh` | Bash orchestration: local + cloud hybrid Omni run (phase1/phase2 controller with budget cross-checks, provider-health polling, and underfill/transient-failure resume logic) |
| `run_omni_remaining_selections.sh` | Bash orchestration: finishes an in-progress campaign selection-by-selection |
| `build_phase1_rerank_bundle.sh` | Bash: bundles Phase-1 candidates + the rerank script/config/dataset into a zip for reranking on a separate GPU machine |
| `create_metric_shard_notebooks.py` | Generates standalone Colab notebooks (into a local `metric_notebooks/` output directory, not checked into this repo) that run each metric (RadGraph, CRIMSON, VERT, FineRadScore, GREEN, HeadCT-ONE) as its own GPU shard — useful for computing the FineRadScore/CRIMSON scores that TextGrad is still missing, see `final_outputs/README.md` |

`audit_phase1_candidates.py` and `rerank_phase1_composite.py` have direct
test coverage — see [`../tests/README.md`](../tests/README.md).

## What used to be here

A previous version of this folder had 8 one-off generation/scoring
scripts (`run_qwen_gen.py`, `run_medgemma_eval.py`,
`run_medgemma_omni_gen.py`, `run_medgemma_textgrad_gen.py`,
`run_gemini_eval.py`, `add_green_scores.py`, `score_model_outputs.py`,
`create_omni_publication_snapshot.py`) written against the original
working repo's file layout. They were removed: none had test coverage,
all referenced files that don't exist in this repo (`Data/omni_*.csv`,
`omni_final_240.csv`, a deleted `results/` snapshot, a personal ngrok
endpoint), and the work they did is already captured in
[`../final_outputs/`](../final_outputs/README.md) — regenerating it isn't
needed to use this repo.
