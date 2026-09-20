# scripts/

A mix of reusable tools and one-off scripts written for specific runs
during the original project. Grouped below by how reusable they actually
are — **read this before running anything in here.**

## Reusable, work as-is in this repo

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
| `create_omni_publication_snapshot.py` | SHA-256 manifest of the publishable working tree |
| `migrate_omni_run_identity.py` | Records a validated implementation-only migration for resumable runs |
| `run_omni_phase2_selection.py` | Runs one verified Phase-2 selection with a live-price preflight |
| `run_omni_phase2_rouge_ablation.py` | Runs a ROUGE-only Phase-2 ablation |
| `run_omni_hybrid_local.ps1` | Windows/PowerShell orchestration: local + cloud hybrid Omni run |
| `run_omni_remaining_selections.sh` | Bash orchestration: finishes an in-progress campaign selection-by-selection |
| `build_phase1_rerank_bundle.ps1` | Windows/PowerShell: bundles Phase-1 candidates for reranking |
| `create_metric_shard_notebooks.py` | Generates the Colab notebooks under `notebooks/omni/` that run each metric (RadGraph, CRIMSON, VERT, FineRadScore, GREEN, HeadCT-ONE) as its own GPU shard |

## One-off scripts from the original project — reference paths that don't exist in this repo

These were written against the original working repo's file layout
(`Data/omni_medgemma.csv`, `omni_final_240.csv`,
`updated_radiology_prompts_TEXTGRAD_eval240.csv`, a `.venv-medgemma-eval`
virtualenv, specific ngrok endpoints) and **will not run unmodified here**.
Kept for reference/provenance of how `final_outputs/` was produced, not as
ready-to-run tools.

| Script | What it did |
|---|---|
| `run_qwen_gen.py` | Generated Qwen3.5-4B outputs via an Ollama-backed proxy |
| `run_medgemma_eval.py` | Generated + scored MedGemma outputs against `omni_final_240.csv` |
| `run_medgemma_omni_gen.py` | Generated fresh MedGemma outputs for the Omni prompt |
| `run_medgemma_textgrad_gen.py` | Generated MedGemma outputs for the TextGrad prompt |
| `run_gemini_eval.py` | Generated + scored Gemini outputs |
| `add_green_scores.py` | Backfilled a `<model>_green` column onto existing result CSVs |
| `score_model_outputs.py` | Scored CSVs in a `model_outputs/` directory against ground truth (ROUGE-L, GREEN, RaTEScore, RadGraph-F1) — the reference implementation for how those metrics were computed; useful to read even where the paths need updating |
