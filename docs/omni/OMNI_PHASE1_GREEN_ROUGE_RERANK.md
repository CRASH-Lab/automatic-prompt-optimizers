# Phase-1 GREEN + ROUGE matched rerank

Use [Omni_Phase1_GREEN_ROUGE_Rerank_A100.ipynb](../../notebooks/omni/Omni_Phase1_GREEN_ROUGE_Rerank_A100.ipynb) with the dedicated bundle:

```text
omni-phase1-green-rouge-vote-a100-20260804.zip
```

The notebook does not rerun any optimizer. It compares the three audited final Phase-1 prompts for each independent task:

```text
CTH_R1, CTH_R2, CTH_R3, CTH_R4,
CXR_R1, CXR_R2, CXR_R3, CXR_R4
```

## Exact selection rule

For each task and engine, the notebook generates a fresh report for the same 20 training records and computes:

```text
row_composite = (GREEN + stemmed_ROUGE-L-F1) / 2
candidate_score = mean(row_composite over the 20 matched records)
winner = argmax(candidate_score)
```

Exact ties retain the declared order GEPA, AutoResearch, Meta-Harness. Each decision is validated against the SHA-256 digest of the exported Phase-1 prompt.

This is 24 evaluator invocations, 480 fresh DeepSeek report generations, and
480 local GREEN evaluations. It follows upstream `optimize_vote`: one direct
evaluator invocation per engine winner, outside the optimizer budgets. Our
candidate-level evaluator aggregates the fixed 20 records. Exact token/USD
usage is checkpointed for reporting, but there is no separate vote token or USD
cap. Therefore, 4M denotes the complete eight-selection optimizer path (32 ×
125k stages); fresh selection inference is reported
separately and is not included in that upstream optimizer budget.

The source contract is pinned to GEPA Omni commit
`e121bfd4762b9c8f32ba4ad12ec3183b79f4f8e1`. The project-specific elements are
the radiology composite evaluator, the 125k-per-optimizer-stage limits,
and the rule that the composite-winning engine supplies the fresh continuation.

## Fixed inference and metric settings

- Model: `deepseek/deepseek-v4-pro`
- Provider: `GMICloud` only; fallbacks disabled
- Temperature: `0.7`
- Top-p: `0.9`
- Report reasoning effort: `none`
- Report maximum: `512` tokens
- GREEN: `StanfordAIMI/GREEN-radllama2-7b`
- GREEN source: `d72c1951e69683b93405968901fd4f14cc6c27b0`
- ROUGE: `rouge-score==0.1.2`, `rougeL`, `use_stemmer=True`
- Default parallelism: three candidate workers within one task; GREEN remains serialized at batch size 1

The GREEN path matches the supplied `GREEN_SCORE_SERVER.ipynb`: official model,
five-value model return, singleton `[reference]`/`[hypothesis]` invocation,
`float(scores[0])`, and `batch_size=1`. The rerank notebook additionally pins
the repository commit and validates the local service identity so reruns use
the same model code.

The notebook reads `OPENROUTER_API_KEY` and optional `HF_TOKEN` from Colab Secrets. No key is stored in the notebook, bundle, checkpoints, or logs.

## Colab walkthrough

1. Open the notebook in an A100 40 GB runtime.
2. Add `OPENROUTER_API_KEY` to Colab Secrets. Add `HF_TOKEN` only if Hugging Face requests authentication.
3. Run Cells 1–9. They mount Drive, upload/extract the bundle, install pinned GREEN, verify CUDA, check all 24 prompt hashes and all eight datasets, and verify the exact GMICloud endpoint. These cells make no report-generation call.
4. Review the printed plan. Set `RUN_PAID_RERANK=True` in Cell 1.
5. Run Cell 10. It saves each generated report before calling GREEN and saves every score directly to Drive. If Colab disconnects, keep the same `RUN_ID`, rerun setup, and rerun Cell 10; completed rows are reused.
6. Run Cell 11. It performs a no-network artifact audit and displays the eight winners.

If an older copy of the notebook reports `ModuleNotFoundError: radiology_omni`
in Cell 8, the editable-install path hook was not loaded by the already-running
Colab kernel. Use the rebuilt notebook and rerun Cells 5–8. The updated Cells 5
and 8 explicitly register `PROJECT_ROOT`, invalidate import caches, and verify
that the imported package resolves inside the uploaded immutable bundle; no
runtime restart is required.

The rerank preflight preserves the immutable Phase-1 configuration. OpenRouter
may lower a provider's live price after Phase 1 completes. A decrease is
accepted and both prices are recorded; an increase still stops before paid
work.

Default Drive output:

```text
/content/drive/MyDrive/LLM_Scoring_Outputs/
  omni_phase1_green_rouge_vote_20260804/
```

Important files are:

```text
winner_summary.csv
winner_summary.json
rerank_audit.json
rerank_manifest.json
evaluations/<selection>/<engine>/reports/*.json
evaluations/<selection>/<engine>/scores/*.json
winners/<selection>/winner_prompt_<selection>.txt
phase2_composite_decisions_handoff.zip
```

## Continue Omni locally

Extract `phase2_composite_decisions_handoff.zip` additively into:

```text
omni_4m_total_campaign/
```

The ZIP is already laid out so every decision lands at:

```text
<selection>/composite_decisions/<selection>.json
```

Do not overwrite or remove any Phase-1 artifact. The later Phase-2 controller
verifies the prompt digests, recomputes the winner from the stored mean
composites, and runs exactly one fresh 125k continuation using that winning
engine. It refuses a second continuation engine for the same task.

## Rebuild the bundle

From PowerShell in the project directory:

```powershell
.\scripts\build_phase1_rerank_bundle.ps1
```

The builder copies only the immutable package source, eight training JSONLs, pinned configuration, audited candidate registries/prompts, notebook, driver, and documentation. It excludes keys, virtual environments, provider logs, and bulky optimizer state.
