# Radiology Omni implementation

The executable entry point is [Omni_Radiology_DeepSeekV4Pro_GREEN_A100.ipynb](../../notebooks/omni/Omni_Radiology_DeepSeekV4Pro_GREEN_A100.ipynb). It keeps GREEN and the complete optimization run inside one Colab GPU runtime and checkpoints every stage directly to Google Drive.

## What is implemented

For each of `CTH_R1`–`CTH_R4` and `CXR_R1`–`CXR_R4`:

1. Start GEPA, AutoResearch, and Meta-Harness from the same baseline prompt.
2. Give **each** Phase-1 engine a separate maximum of 125,000 OpenRouter tokens and $0.109375 for the current selection.
3. Score its candidates on the 20 training reports using

   ```text
   per_example_i = (GREEN_i + ROUGE-L-F1_i) / 2
   candidate_score = mean_i(per_example_i)
   winner = argmax_engine(candidate_score)
   ```

4. Start a fresh instance of that selection's winning engine, seed it with the winning prompt, and give that Phase-2 run a separate 125,000-token/$0.109375 maximum.
5. Save the final prompt and all audit/checkpoint artifacts, then advance to the next selection.

Selections are processed independently and sequentially. With `PHASE1_PARALLEL=True`, the three Phase-1 engines for the **current** selection can run concurrently, but Phase 2 still waits for all three results and the next selection does not start until the current selection is complete.

This is the **dynamic Omni winner-continue variant** requested for this experiment. The upstream blog demonstrates fixed continuation variants (`omni-GEPA`, `omni-AutoResearch`, and `omni-Meta-Harness`); here the continuation engine is whichever engine won Phase 1 for that selection. Winner selection itself exactly follows upstream `optimize_best_of`: `max(result.best_score)`, with no extra re-score. Exact ties retain the declared order GEPA → AutoResearch → Meta-Harness.

The old MIPRO, SIMBA, and TextGrad results are not inputs to this run and are not rerun.

The notebook passes `configs/omni_radiology_deepseek_v4pro_4m_total.json` explicitly to both the plan and paid CLI commands. That strict JSON has the same shape as the serialized Python configuration; unknown fields fail instead of being ignored. The `4m_total` run ID and Drive directory prevent legacy 1M-stage checkpoints from being reused.

## Matched budget

The 4M/$3.50 cap applies to the **complete eight-selection campaign**. Each selection receives an equal 500k-token/$0.4375 allocation.

| Stage for one selection | Token maximum | USD maximum |
|---|---:|---:|
| Phase 1 GEPA | 125,000 | $0.109375 |
| Phase 1 AutoResearch | 125,000 | $0.109375 |
| Phase 1 Meta-Harness | 125,000 | $0.109375 |
| Phase 2 fresh winning engine | 125,000 | $0.109375 |
| **One selection maximum** | **500,000** | **$0.4375** |

Consequently, the complete eight-selection experiment has a hard aggregate maximum of:

```text
8 selections × 500,000 tokens = 4,000,000 tokens
8 selections × $0.4375 = $3.50
```

For example, `CTH_R1` can consume up to 125k tokens in GEPA + 125k in AutoResearch + 125k in Meta-Harness. The composite metric selects the Phase-1 winner, and a fresh instance of that winning engine can consume the last 125k. Only after that 500k-capped selection finishes does the pipeline move to `CTH_R2`.

Every DeepSeek V4 Pro call is counted: report-generation prompts, report completions, optimizer messages, tool calls, and reasoning tokens. The ledger uses OpenRouter `usage.total_tokens`; reasoning is already included in completion usage and is not added twice. Before dispatch, the request reserves a conservative UTF-8 input bound plus its output ceiling. Near a limit, the output ceiling is automatically reduced. The run stops at or below the cap; it never sends padding calls merely to reach exactly 4M.

The $3.50 **campaign** limit is an independent ceiling. At the pinned first-party price configuration ($0.435/M input and $0.87/M output), the all-output worst case for the complete 4M-token campaign is $3.48. Before any generation, a free OpenRouter endpoint-metadata preflight verifies the exact `DeepSeek` route, prices, context length, output limit, status, and required parameters. Every paid response must then include native `usage.cost`; the run fails closed if it does not.

`max_evals=1,000,000` is intentionally non-binding for this experiment. It counts `(candidate, training example)` evaluations, while the 125k-token/$0.109375 ledger is the governing stage cap. AutoResearch may spend evaluation units on diagnostic subsets; only a full-selection result can become its winner.

## Model and metric settings

- OpenRouter model: `deepseek/deepseek-v4-pro`
- Provider: first-party `DeepSeek` only
- Provider fallbacks: disabled
- Unsupported parameter dropping: disabled through `require_parameters`
- Temperature: `0.7` for every OpenRouter call
- Top-p: `0.9` for every OpenRouter call
- Optimizer output ceiling: `32,768` tokens, dynamically clamped by remaining budget
- Report output ceiling: `512` tokens
- Reasoning effort: `high` for both optimizer and report calls (the model card documents `high` and `xhigh`, not `none`)
- GREEN: `StanfordAIMI/GREEN-radllama2-7b`, exact `greenmetrics.py` invocation
- ROUGE: stemmed ROUGE-L F1 from `rouge-score`

The model's native 1,048,576-token context is not manually truncated and is verified by the free endpoint preflight. The 32,768 value is an output ceiling for optimizer turns, not a fabricated context-window setting.

## Why GREEN really runs on the Colab GPU

The notebook installs the same versions listed in `greenmetrics.py`, loads `GREEN-radllama2-7b` in a local service process on the same Colab VM, and verifies CUDA before any paid call. The runtime wrapper intentionally preserves these exact operations:

```python
model = GREEN("StanfordAIMI/GREEN-radllama2-7b", output_dir=".")
model.batch_size = 1
with torch.inference_mode():
    result = model([reference], [hypothesis])
score = float(result[2][0])
```

The loopback endpoint is only an internal interface between the optimizers and the single GPU-resident model. It is never exposed through ngrok or another public tunnel. GREEN failures retry and then abort the run; they are never silently changed to zero.

## Colab walkthrough

1. In Google Colab, select an A100 40GB runtime.
2. Add `OPENROUTER_API_KEY` and `HF_TOKEN` under **Secrets**. Do not paste either key into a code cell.
3. Upload `radiology-omni-colab-4m-total.zip` when Cell 3 asks for it.
4. Run Cells 1–9. These mount Drive, install/verify the pinned environment, load GREEN on the GPU, test GREEN, validate all 160 training rows, and print the plan. They make no paid OpenRouter call.
5. Set `RUN_PAID_SMOKE=True` in Cell 1 and rerun Cell 10. The default smoke runs the complete four-stage process for `CTH_R1`, with its proportional maximum of 500,000 tokens and $0.4375. This is additional pilot compute and is not part of the eight-selection paper campaign.
6. Run Cell 12 and inspect the smoke diagnostics, especially the empty-report and `finish_reason="length"` rates. Do not launch the paper run if the model is returning empty or systematically truncated reports. If satisfactory, set `RUN_FULL_EXPERIMENT=True` and run Cell 11. Smoke and paper runs deliberately use separate `__smoke` and `__full` Drive roots; the smoke is an additional cost and can never contaminate the paper run.
7. Run Cell 12 to verify each selection's 500k/$0.4375 allocation, the aggregate 4M/$3.50 cap, and the final prompt files.

If Colab disconnects, reconnect, run the setup/GREEN cells, keep the same `RUN_ID`, and rerun Cell 10 or 11. Completed stages are skipped and completed report rows from an interrupted candidate are recovered once from their durable JSONL checkpoint. A request with an unknown outcome (process death, timeout, malformed response) is conservatively charged at its full reservation, preventing accidental overspend. The run also fingerprints its configuration, all eight training files, and implementation sources; changed inputs require a new `RUN_ID`.

## Output layout

```text
<FULL_RUN_ROOT>/
├── run_manifest.json
├── run_summary.json
├── budget_audit.json
├── audits/<selection>.json
├── decisions/<selection>.json
├── checkpoints/.complete/...
├── stages/
│   ├── phase1/<engine>/<selection>/
│   │   ├── ledger.json
│   │   ├── usage.jsonl
│   │   ├── evaluation_examples.jsonl
│   │   ├── engine_state/...
│   │   └── result.json
│   └── phase2/<winning_engine>/<selection>/...
└── omni_4m_outputs/<selection>/
    ├── optimized_omni_prompt_<selection>.txt
    ├── optimized_omni_program_<selection>.json
    └── omni_result.json
```

`omni_4m_outputs` preserves the existing downstream scoring-pipeline discovery contract. The manifest and budget audit make the semantics explicit: 4M is the hard maximum for the complete campaign, and 500k is the proportional maximum for each of its eight selections. A valid optimizer may stop earlier because of its evaluation or plateau condition. The optimizer itself reads only `dataset_jsonl/*/train/...`; its strict loader rejects any path containing a `test` component.

## Reproducibility pins and upstream correspondence

- GEPA feature branch commit: `e121bfd4762b9c8f32ba4ad12ec3183b79f4f8e1`
- GREEN repository commit: `d72c1951e69683b93405968901fd4f14cc6c27b0`
- Official GEPA is used directly for the GEPA engine.
- AutoResearch preserves the long-lived agent-owned experiment loop, visible training artifacts, optional subset diagnosis, evaluation, and strict automatic promotion of the best full-selection candidate; `keep_candidate` confirms that best. It swaps the Claude Code process for an OpenRouter tool-agent constrained to its work directory.
- Meta-Harness preserves the framework-owned outer loop, fresh proposer conversation per iteration, up to three diverse candidates, full fixed evaluation, strict overall/per-example frontier, and persistent traces, with the same OpenRouter substitution.

Primary upstream references: [Omni blog](https://gepa-ai.github.io/gepa/blog/2026/07/22/optimize-anything-omni/), [pinned `optimize_anything.py`](https://github.com/gepa-ai/gepa/blob/e121bfd4762b9c8f32ba4ad12ec3183b79f4f8e1/src/gepa/optimize_anything.py), [pinned ensemble winner code](https://github.com/gepa-ai/gepa/blob/e121bfd4762b9c8f32ba4ad12ec3183b79f4f8e1/src/gepa/oa/ensemble.py), and [the supplied paper](https://arxiv.org/pdf/2605.19633).

## Credential warning

An OpenRouter credential was previously pasted into chat. Treat it as exposed: revoke it in OpenRouter, create a replacement, and store only the replacement in Colab Secrets. No credential is written by this package, notebook, manifest, usage log, or checkpoint.
