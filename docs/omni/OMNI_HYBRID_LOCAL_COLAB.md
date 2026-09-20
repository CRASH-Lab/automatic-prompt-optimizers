# Hybrid Omni: local controller + Colab GREEN

This workflow keeps DeepSeek/OpenRouter optimization and checkpoints on the 8 GB laptop while an A100 Colab runtime supplies the GREEN metric. It does **not** load Torch or the 7B GREEN model locally.

## Why Colab must remain live

GEPA, AutoResearch, and Meta-Harness are adaptive. Every candidate is used to generate reports and immediately receives

```text
mean_i((GREEN_i + stemmed_ROUGE-L-F1_i) / 2)
```

before the optimizer proposes its next candidate. Consequently, it is not scientifically valid to generate a complete Phase 1 locally and score only the final prompts later. Colab GREEN must be reachable throughout Phase 1 and again throughout Phase 2.

The exact split implemented here is:

```text
Laptop Phase 1, per selection:
  GEPA           106.25k-125k tokens, <= $0.11875
  AutoResearch   106.25k-125k tokens, <= $0.11875
  Meta-Harness   106.25k-125k tokens, <= $0.11875
  choose argmax of the composite score

Laptop Phase 2, per selection:
  fresh instance of that winning family: 106.25k-125k tokens, <= $0.11875

Colab A100:
  synchronous pinned GREEN scoring during both phases
```

The 125k-token and $0.11875 values are hard ceilings in the StreamLake execution config. In addition, a completed stage must account for at least 106,250 total OpenRouter tokens, preserving the 85%-100% utilization band. `max_evals=1,000,000` is intentionally non-binding, and the OpenRouter-native engines use that same non-binding outer-iteration ceiling. This prevents the former 100-iteration default from ending a stage arbitrarily early; the shared token/USD ledger remains the hard spending stop.

After an engine returns, the runner audits its persisted ledger before writing `result.json` or a completion marker. Usage below 106,250 or above 125,000 fails closed. An underfilled stage retains its engine state and ledger, is not marked complete, and the same command resumes that state. Phase-1 and full-run audits independently recheck every stage, not only the aggregate.

The controller (`scripts/run_omni_hybrid_local.sh`) automatically resumes only a freshly audited underfilled stage and only when its ledger increased during the preceding attempt. It stops on any other error or on a zero-progress retry, so a broken endpoint cannot create an infinite retry loop. `STAGE_START`, `STAGE_COMPLETE`, and `UNDERFILL_RESUME` lines expose the check after every optimizer.

The 125k figure counts **all OpenRouter tokens in that stage**: optimizer/proposer calls plus the report generations used to evaluate candidates. It is not a proposer-only allowance followed by unmetered evaluation.

The two stage caps are enforced independently:

```text
input_tokens + output_tokens <= 125,000
0.472758 * input_tokens / 1,000,000
  + 0.945516 * output_tokens / 1,000,000 <= $0.11875
```

The account's first-party DeepSeek route is currently blocked by its OpenRouter provider/privacy settings. The runnable config therefore pins the same `deepseek/deepseek-v4-pro` model to StreamLake, disables fallbacks, and records StreamLake's live context and prices. At those pinned rates, an all-output 125k-token stage costs at most $0.1181895, so the $0.11875 ceiling cannot prematurely prevent reaching the token ceiling. The permitted completion band is 106,250 through 125,000 tokens. The preflight aborts before paid work if the live provider, route, context, supported parameters, or rates differ.

You may independently audit the final `argmax` later in Colab using the three stored Phase-1 scores. You cannot defer GREEN/composite feedback itself: every engine needs that feedback during Phase 1 to choose its next proposal. Re-scoring only the final prompts afterward would define a different algorithm.

## Security boundary

The secure bridge uses HTTPS plus a bearer token stored only in `GREEN_API_TOKEN`. The token is not put in the URL, command line, manifest, checkpoint, or logs. Nevertheless, ngrok is a third-party network transit. Do not send PHI or restricted clinical data through it unless that use is approved by your institution. If it is not approved, run the optimizer inside Colab with loopback GREEN instead.

The OpenRouter key is never written to this repository, a config, or an output artifact. Rotate the exposed key after the run.

## 1. Start the A100 GREEN bridge

Open `GREEN_Remote_A100_Secure.ipynb` in an A100 40 GB Colab runtime. Add these Colab Secrets:

- `HF_TOKEN`
- `NGROK_AUTHTOKEN`
- `GREEN_API_TOKEN` — generate a new long random value; do not reuse an API key

The notebook defaults to `START_SECURE_GREEN_BRIDGE=False`. Review the cells, change it to `True`, run them, and copy the printed HTTPS GREEN URL. Leave the runtime connected. The notebook makes no OpenRouter request.

## 2. Prepare the lightweight laptop environment

From the project root:

```bash
python3 -m venv .venv-omni-local
.venv-omni-local/bin/python3 -m pip install -r requirements-omni-local.txt
.venv-omni-local/bin/python3 -m pip install -e .
```

This environment intentionally excludes GREEN, PyTorch, FastAPI, and CUDA packages.

Load secrets into only the current shell session without placing their values in command history:

```bash
read -r -s -p "Replacement OpenRouter key: " OPENROUTER_API_KEY; export OPENROUTER_API_KEY; echo
read -r -s -p "GREEN bridge token: " GREEN_API_TOKEN; export GREEN_API_TOKEN; echo
export GREEN_URL="https://<the-ngrok-host>"
```

Verify GREEN before any paid request:

```bash
.venv-omni-local/bin/python3 -m radiology_omni green-health --url "$GREEN_URL"
```

## 3. Run only CTH_R1 Phase 1 first

The safe default controller processes only the first requested selection and
runs the three engines serially. Phase 1 doesn't call GREEN at all (it's
deferred to the separate matched rerank step — see
[OMNI_PHASE1_GREEN_ROUGE_RERANK.md](OMNI_PHASE1_GREEN_ROUGE_RERANK.md)), so
`GREEN_URL` isn't needed here:

```bash
./scripts/run_omni_hybrid_local.sh \
  --phase phase1 \
  --selections CTH_R1 \
  --confirm-paid-run
```

Maximum pilot exposure:

```text
CTH_R1 Phase 1 = 3 independent stages x 125k tokens / $0.11875
               = 375k tokens / $0.35625 maximum
```

Inspect:

```text
hybrid_omni_runs_streamlake_phase1_20260803/CTH_R1/
├── phase1_budget_audit.json
├── phase1_audits/CTH_R1.json
├── phase1_winners/CTH_R1/winner_prompt_CTH_R1.txt
├── decisions/CTH_R1.json
└── stages/phase1/<engine>/CTH_R1/
    ├── ledger.json
    ├── stage_audit.json
    ├── usage.jsonl
    ├── evaluation_examples.jsonl
    └── result.json
```

Every one of the three `ledger.json` files must declare `token_limit=125000` and `cost_limit_usd=0.11875`, and must account for 106,250-125,000 tokens. Immediately after each optimizer returns, `stage_audit.json` records its individual check and only then can the completion marker be written. The aggregate Phase-1 audit must declare `minimum_stage_tokens=106250`, `token_cap=375000`, `usd_cap=0.35625`, `stage_ledgers=3`, and `within_required_token_band=true`. Its `stage_token_usage` rows provide the mandatory per-optimizer check.

## 4. Continue Phase 1 after inspection

Running the default list with `--run-all` resumes the completed CTH_R1 stages and then processes the remaining selections, one independent output root at a time:

```bash
./scripts/run_omni_hybrid_local.sh \
  --phase phase1 \
  --run-all \
  --confirm-paid-run
```

The all-eight Phase-1 ceiling is 3M tokens / $2.85. Colab must remain reachable. If it disconnects, restart the secure bridge, update `GREEN_URL`, and rerun the same command; the checkpointed stages resume.

## 5. Stop after Phase 1

This walkthrough deliberately stops after `--phase phase1`. It does not launch the continuation layer during this run. Phase 2 remains available (`--phase phase2` on the same controller) for a later, separately authorized step, after the three Phase-1 outputs for every selection have been inspected.

## Cost envelope

```text
One selection Phase 1: <= 375k / $0.35625
One selection Phase 2: <= 125k / $0.11875
One selection full Omni: <= 500k / $0.475

All eight Phase 1: <= 3M / $2.85
All eight Phase 2: <= 1M / $0.95
All eight full Omni: <= 4M / $3.80
```

A separate pilot that is later discarded is additional spend. The controller instead resumes the inspected CTH_R1 production checkpoints so the pilot work is retained.
