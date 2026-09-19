# Omni Phase 1: ROUGE-guided optimization in Colab

## Protocol implemented

Each of the eight selections is an independent optimization task. For one
selection, Phase 1 runs:

1. GEPA with a 125,000-token / $0.171875 stage cap.
2. AutoResearch with a separate 125,000-token / $0.171875 stage cap.
3. Meta-Harness with a separate 125,000-token / $0.171875 stage cap.

All three optimize the arithmetic mean of stemmed ROUGE-L F1 over that
selection's 20 training examples. GREEN is not called in Phase 1.

The code exports all three prompts. It does not use the Phase-1 ROUGE values to
declare an Omni winner. The later GPU step must generate a matched report set
for each prompt, compute

```text
mean_i((GREEN_i + ROUGE_L_F1_i) / 2)
```

and select the per-selection argmax. Only then can the fresh 125k-token
continuation stage start.

This is deliberately `optimize_parallel` followed by a vote-style common
re-score. It must not be described as upstream `optimize_best_of`, because that
helper immediately returns `max(result.best_score)` and performs no later
re-score.

## Evidence from the original experiment

The private repository was read through the authenticated GitHub CLI and pinned
for provenance:

- Repository: `CRASH-Lab/prompt-optimisers`
- Commit: `a1fc41bd8edf0f51732e1e000c5dc20f2fd06f5c`
- `gepa.py` blob: `3d5b458fbdaf37255e11162c844bd3221774fd40`

At that revision, `gepa.py` constructs a stemmed `rougeL` scorer, returns its
F1 value from `metric`, passes `metric` to `GEPA`, and compiles on the training
examples. It contains no GREEN call. The local GEPA, SIMBA, MIPRO, and TextGrad
experiments follow the same ROUGE-guided optimization pattern.

The old code's sampling configuration is not identical to the new experiment:
it used temperature 0.0 for report generation and 1.0 for reflection. The new
protocol intentionally fixes both proposal and report calls to DeepSeek V4 Pro
with temperature 0.7 and top-p 0.9.

## Files to use

- `Omni_Phase1_ROUGE_OpenRouter_Colab.ipynb` — run this in Colab.
- `radiology-omni-phase1-rouge-20260803.zip` — upload when Cell 3 asks.
- `radiology_omni/evaluator.py` — contains the GREEN-free
  `RadiologyRougeEvaluator` and the later composite evaluator.
- `radiology_omni/runner.py` — runs, audits, resumes, and exports the three
  Phase-1 candidates without a premature winner.
- `configs/omni_radiology_deepseek_v4pro_gmicloud_4m_total.json` —
  fixed model, provider route, sampling settings, and budgets.

## Colab walkthrough

1. Upload `Omni_Phase1_ROUGE_OpenRouter_Colab.ipynb` to Colab.
2. Add `OPENROUTER_API_KEY` in Colab Secrets. Do not paste it into a cell.
3. Run Cells 1–5. Cell 5 prints a no-generation plan and confirms that GREEN is
   not required in Phase 1.
4. Run Cell 6 to enable interruption-safe Drive synchronization.
5. Run Cell 7. It processes all eight selections serially and automatically
   resumes only a verified underfilled stage. Any provider, identity, metric,
   or budget error stops the run instead of being silently retried.
6. Run Cell 8. It requires exactly 24 completed optimizer stages, checks every
   stage is within 106,250–125,000 tokens, and writes a handoff ZIP.

The notebook writes to:

```text
/content/drive/MyDrive/LLM_Scoring_Outputs/omni_phase1_rouge_20260803/
```

For each selection, the three prompt files and their hashes are under:

```text
<selection>/phase1_candidates/<selection>/candidate_registry.json
<selection>/phase1_candidates/<selection>/optimized_gepa_prompt_<selection>.txt
<selection>/phase1_candidates/<selection>/optimized_autoresearch_prompt_<selection>.txt
<selection>/phase1_candidates/<selection>/optimized_meta_harness_prompt_<selection>.txt
```

## Budget interpretation

- Phase 1 per selection: at most 375k tokens / $0.515625.
- Later continuation per selection: at most 125k tokens / $0.171875.
- Full protocol per selection: at most 500k tokens / $0.6875.
- Phase 1 over eight selections: at most 3M tokens / $4.125.
- Full protocol over eight selections: at most 4M tokens / $5.50.

The USD and token ceilings are simultaneous hard caps. Provider-reported token
usage and cost are persisted after every request. A stage is publishable only
when its audited usage is within the preregistered 106,250–125,000-token band.
