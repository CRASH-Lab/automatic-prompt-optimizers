# Compute Analysis: Prompt Optimization Methods

**Dataset:** Radiology report generation — 8 selections (CTH_R1–R4, CXR_R1–R4), 20 training / 30 test examples per selection  
**Generation model:** `ollama_chat/qwen3.5:4b` (local Ollama, zero API cost)  
**Reflection model:** `openrouter/openai/gpt-5.4-mini` (OpenRouter API, billed per token)  
**Note:** All four optimizers completed all 8 selections. TextGrad run completed 2026-05-19.

> **Provenance note:** the per-run summary JSON files cited in the "Data
> Sources" section (§12) below were the original inputs to this analysis
> at the time it was written, but are run logs from the original working
> repository and are not included here. The token/cost/timing figures
> reported throughout this document are the analysis's conclusions, not
> reproducible from this repository alone.

---

## Part I — Framework Analysis and Experimental Design

### 1. Common Optimization Pattern Across All Frameworks

All four frameworks follow the same fundamental optimization loop, differing only in how they implement each step:

```
Prompt + Input → Generation LLM → Output
Output is evaluated (metric function or LLM judge)
Feedback is generated (numeric score, textual critique, or candidate instruction)
Prompt is updated (gradient step, Bayesian proposal, or mutation/merge)
Repeat until stopping condition is met
```

Hyperparameters across all frameworks serve the same three purposes:
- **Budget control** — how many times the loop runs
- **Feedback quality** — how feedback is generated and aggregated
- **Update control** — how prompt changes are constrained and applied

---

### 2. Framework Mechanisms and Hyperparameters

#### 2.1 TextGrad

**Mechanism:** Treats textual feedback as gradients in an analogy to backpropagation. Each training example produces a forward pass (generation), a loss evaluation (LLM critique), and a backward pass (critique propagated as a textual gradient). The prompt is updated via Textual Gradient Descent (TGD) after each batch.

```
Forward pass:   prompt + input → output (generation LLM)
Loss:           evaluator LLM critiques output against gold
Backward pass:  critique treated as ∂L/∂prompt
Update:         prompt edited by optimizer LLM using accumulated gradients
```

**Hyperparameters and literature values:**

| Parameter | Role | Values from literature | Our setting |
|---|---|---|---|
| `num_iterations` | Number of TGD steps | 3 (GPQA), 5 (code), 10–12 (prompt opt.) | **20** |
| `batch_size` | Examples per update step | 3 (paper) | **4** |
| `gradient_memory` / `momentum_window` | Past gradient window for TGD momentum | 0–1 (most common), 2–3 (rare) | **0** |
| Constraints | Natural language guards against hallucination | Task-specific | None used |
| Demonstrations | In-context examples included in prompt | 0 (TextGrad uses instructions only) | **0** |
| Evaluator / engine model | Generates textual gradients | Strong model preferred | `gpt-5.4-mini` |

**Compute per iteration (batch_size=4):**
- 1 forward pass per example → `batch_size` generation calls
- 1 loss evaluation per example → `batch_size` reflection calls  
- 2 backward calls per example (input + system prompt) → `2 × batch_size` reflection calls
- 1 optimizer step → 1 reflection call
- **Total per iteration:** `batch_size` gen calls + `(3 × batch_size + 1)` refl calls

---

#### 2.2 MIPROv2

**Mechanism:** Bayesian-optimized prompt search. Proposes a pool of candidate instructions (and optionally few-shot demonstrations), then uses Bayesian optimization (Optuna TPE sampler) to navigate the instruction–demonstration configuration space across `num_trials` evaluation rounds.

```
Propose candidates:  reflection LLM generates num_candidates instruction variants
Bootstrap demos:     task LLM generates demonstrations from training set
Bayesian search:     Optuna selects which (instruction, demo) pair to evaluate next
Evaluate:            task LLM runs selected configuration on full training set
Repeat:              for num_trials iterations
```

**Hyperparameters and literature values:**

| Parameter | Role | Values from literature | Our setting |
|---|---|---|---|
| `num_trials` | Bayesian optimization evaluations | 5–20 trials | **24** |
| `num_candidates` | Candidate instruction pool size | 4–8 | **4** |
| `max_bootstrapped_demos` | Max bootstrapped few-shot demos | 4–8 | **3** |
| `max_labeled_demos` | Max labeled few-shot demos | 4–8 | **3** |
| `minibatch_size` | Evaluation batch size per trial | 16–50 | **16** |
| `minibatch` | Whether to use minibatch evaluation | True/False | **False** |

**Compute:**  
Generation calls ≈ `num_trials × dataset_size` (full dataset per trial, since `minibatch=False`).  
Reflection calls ≈ `num_candidates` (proposals only; no per-example reflection).  
MIPROv2 is the most generation-heavy and reflection-sparse of all four methods.

---

#### 2.3 GEPA

**Mechanism:** Evolutionary prompt optimization. Maintains a population of prompt candidates, iteratively mutates and merges candidates using LLM reflection, and selects survivors via a Pareto frontier of validation scores.

```
Evaluate candidates:   generation LLM scores each candidate on training examples
Reflect:               reflection LLM generates improved instruction variants
Mutate / merge:        candidates are combined and refined
Pareto selection:      stochastic selection from Pareto frontier of scores
Repeat:                until max_metric_calls is exhausted
```

**Hyperparameters and literature values:**

| Parameter | Role | Values from literature | Our setting |
|---|---|---|---|
| `max_metric_calls` | Total rollout / evaluation budget | 2,000–7,000 (paper) | **400** |
| `minibatch_size` | Examples per evaluation step | 3 (paper) | default (not set) |
| `max_merges` | Max merge operations across run | 5 (paper) | default |
| `candidate_selection_strategy` | Survivor selection method | `"pareto"` (default) | **`"pareto"`** |
| Reflection LLM | Generates candidate mutations | Same or stronger backbone | `gpt-5.4-mini` |
| Decoding (Qwen 3): temperature | Generation parameters | 0.6 (paper, Qwen 3 8B) | 0.0 (deterministic) |

> **Note:** Our `max_metric_calls=400` is substantially below the 2,000–7,000 range cited in the GEPA paper for their own experiments. This was a deliberate choice to keep the budget comparable to the other three methods in this study.

---

#### 2.4 SIMBA

**Mechanism:** Stochastic Introspective Mini-Batch Ascent. Samples mini-batches from training data, identifies difficult or inconsistent examples, generates new candidate prompt rules or demonstrations via an LLM, and iteratively improves the prompt through scored candidate selection.

```
Sample batch:        random mini-batch from training set
Generate candidates: reflection LLM proposes num_candidates new program variants
Evaluate:            each candidate scored on the mini-batch
Select best:         highest-scoring candidate replaces current program
Repeat:              for max_steps steps
```

**Hyperparameters and literature values:**

| Parameter | Role | Values from literature | Our setting |
|---|---|---|---|
| `max_steps` | Number of optimization steps | 5–12 | **12** |
| `bsize` (batch size) | Mini-batch size per step | 4–16 | **4** |
| `num_candidates` | Candidate programs per step | 2–5 | **4** |
| `max_demos` | Max demonstrations per predictor | 0–3 | **1** |
| Prompt model | Generates candidate mutations | Strong model preferred | `gpt-5.4-mini` |

**Compute:**  
Generation calls ≈ `max_steps × bsize × (num_candidates + 2)` (candidates + baseline + current).  
Reflection calls ≈ `max_steps × num_candidates` (one proposal call per candidate per step).

---

### 3. Cross-Framework Hyperparameter Taxonomy

#### 3.1 Parameters common to all frameworks

| Conceptual parameter | TextGrad | MIPROv2 | GEPA | SIMBA | Role |
|---|---|---|---|---|---|
| Generation / backbone model | ✔ | ✔ | ✔ | ✔ | LLM that generates outputs |
| Evaluation metric | ✔ | ✔ | ✔ | ✔ | Scoring function for improvement |
| Optimization budget | `iterations` | `num_trials` | `max_metric_calls` | `max_steps` | Prevents unbounded compute |
| Mini-batch / data subset | `batch_size` | `minibatch_size` | `minibatch_size` | `bsize` | Full-dataset eval every step is too expensive |
| Candidate generation | prompt update | instruction proposals | mutations | new programs | All methods explore alternatives |
| Stopping criterion | iteration limit | trial limit | call budget | step limit | Required for reproducibility |
| Parallelism | optional | optional | optional | optional | Speed optimization, not core logic |

#### 3.2 Required vs optional parameters per framework

| Parameter | TextGrad | MIPROv2 | GEPA | SIMBA |
|---|---|---|---|---|
| **Required** | Forward model, evaluator model, engine model, `num_iterations`, optimizer system prompt | Prompt model, evaluation metric, `num_trials`, `minibatch_size`, `num_candidates` | `max_metric_calls`, `reflection_lm`, `candidate_selection_strategy`, metric | Metric, `max_steps`, `bsize`, `num_candidates` |
| **Optional / tuning** | Gradient window, momentum window, in-context examples, constraints | Teacher model, bootstrapped demos, instruction history, full eval frequency | Merge settings, `max_merge_invocations`, `skip_perfect_score`, `num_threads` | `max_demos`, prompt model, teacher settings, `num_threads` |

#### 3.3 Optional parameters that directly affect compute, cost, and runtime

**TextGrad:**

| Parameter | Effect on compute |
|---|---|
| `num_iterations` | Linear multiplier on all LLM calls; higher = more cost + more optimization |
| `batch_size` | Linear multiplier on forward/backward passes per iteration |

**MIPROv2:**

| Parameter | Effect on compute |
|---|---|
| `num_trials` | Primary cost multiplier; directly scales total API calls |
| `max_bootstrapped_demos` | More demos = more generation runs during bootstrapping |
| `max_labeled_demos` | Affects initial setup compute |
| `minibatch_size` | Larger batches = more parallel evaluations per trial |

**GEPA:**

| Parameter | Effect on compute |
|---|---|
| `max_metric_calls` | Primary cost limiter; GEPA stops when exhausted |
| `max_full_evals` | Each full eval runs on entire validation set |
| `reflection_minibatch_size` | Larger = more LLM calls per reflection step |

**SIMBA:**

| Parameter | Effect on compute |
|---|---|
| `max_steps` | Directly multiplies total runtime and cost |
| `bsize` | Combined with `num_candidates`: determines LLM calls per step |
| `num_candidates` | Linear multiplier on calls per step |

---

### 4. Rollout-Based Compute Budget Design

#### 4.1 Definition of a rollout

A rollout is defined as **one evaluation of a model's output on a single training example**:

> Model output (given prompt + input) + metric evaluation = 1 rollout

This is the atomic unit of compute shared across all four frameworks. One rollout consumes generation tokens (local model) and optionally metric tokens (if the metric is LLM-based).

#### 4.2 Rollout calculation per framework

**GEPA:**
```
Total rollouts = max_metric_calls
Target: 400 rollouts → max_metric_calls = 400
```

**MIPROv2:**
```
Total rollouts = num_trials × dataset_size
Target: 400 rollouts → 10 × 40 = 400 → num_trials = 10
```

**SIMBA:**
```
Total rollouts = max_steps × bsize × num_candidates
Target: 400 rollouts → x × 4 × 4 = 400 → max_steps = 25
  (or conservatively: 20 × 5 × 4 = 400 → max_steps=20, bsize=5)
```

**TextGrad:**
```
Core rollouts = iterations × batch_size  (forward passes only)
Full accounting = iterations × (batch_size + batch_size + batch_size×2 + 1)
             = iterations × (3×batch_size + 1)
             (forward + loss eval + 2× backward + optimizer step)

For parity with 400 GEPA rollouts on forward passes only:
  iterations=44, batch_size=4 → 44 × (4+4+1) = 396 calls (closest to 400)
For lower cost: iterations=20, batch_size=4 → 80 forward + 260 reflection
```

> **Important limitation:** One rollout does not consume the same compute across all frameworks. GEPA and SIMBA generate multiple candidate prompts per rollout cycle; MIPROv2 runs full-dataset evaluations; TextGrad adds backward passes. The rollout count is a practical approximation, not an exact compute equivalence.

#### 4.3 Planned parameter values (initial design)

The following values were derived from the rollout calculations above as the initial target configuration:

| Parameter | GEPA | MIPROv2 | SIMBA | TextGrad |
|---|---|---|---|---|
| Primary budget | `max_metric_calls=400` | `num_trials=10` | `max_steps=20, bsize=5` | `iterations=20, batch_size=4` |
| Candidates | — | `num_candidates=4` | `num_candidates=4` | — |
| Demos | — | `max_labeled_demos=0 or 3` | `max_demos=0 or same as MIPRO` | 0 (instructions only) |
| Gradient window | — | — | — | 0 or 1 (conservative) |
| Target rollouts | 400 | 400 | 400 | 80 (forward) / 260 (refl) |

#### 4.4 Actual parameters used in experiments

The executed experiments deviated from the initial plan. The final parameters used are:

| Parameter | GEPA | MIPROv2 | SIMBA | TextGrad |
|---|---|---|---|---|
| Primary budget | `max_metric_calls=400` | `num_trials=24` | `max_steps=12, bsize=4` | `iterations=20, batch_size=4` |
| Candidates | — | `num_candidates=4` | `num_candidates=4` | — |
| Demos | — | `max_bootstrapped_demos=3, max_labeled_demos=3` | `max_demos=1` | 0 |
| Gradient window | — | — | — | `gradient_memory=0` |
| Optimizer | `candidate_selection=pareto` | `minibatch=False` | — | `optimizer=tgd` |
| Threads | 1 | 1 | 1 | 1 |

**Deviations from plan:**
- MIPROv2 `num_trials` increased from 10 → 24 (deeper Bayesian search)
- SIMBA `max_steps` reduced from 20 → 12; `bsize` reduced from 5 → 4 (more conservative budget)
- SIMBA `max_demos` set to 1 (not 0); MIPROv2 demos enabled with 3 bootstrapped + 3 labeled
- TextGrad matches plan exactly

> These hyperparameters were set by the authors to complete each selection within a practical single-session time window on the target hardware. They were not derived from published benchmark recommendations.

---

### 5. Notes on Compute Estimation Limitations

1. **Rollout parity is approximate, not exact.** Each framework has a different internal cost per rollout cycle. TextGrad adds backward passes; SIMBA generates multiple candidates per step; GEPA uses Pareto-based evolutionary selection with unpredictable reflection depth.

2. **Optional parameters directly affect compute.** Increasing demos (`max_demos`, `max_bootstrapped_demos`), candidates (`num_candidates`), or gradient memory (`gradient_memory`) adds compute beyond what rollout counts capture.

3. **Token counts matter as much as call counts.** Two reflection calls with 50,000 tokens each cost far more than two calls with 1,000 tokens. Token-level analysis is required alongside call-level analysis.

4. **Two separate compute resources exist.** Generation (local Qwen, zero API cost) and reflection (GPT-5.4-mini via OpenRouter, billed per token) are fundamentally different resources and cannot be collapsed into a single compute number.

5. **Optional parameters can be tuned after observing initial run behaviour.** Initial runs with conservative values should establish baseline compute profiles before any optional parameter exploration.

---

## Part II — Measured Compute Data

**Dataset:** Radiology report generation (8 selections: CTH_R1–R4, CXR_R1–R4, 20 training examples each)  
**Generation model:** `ollama_chat/qwen3.5:4b` (local, zero API cost)  
**Reflection model:** `openrouter/openai/gpt-5.4-mini` (OpenRouter API, billed per token)

---

### 6. Actual Measured Data (from run summary JSONs)

#### 6.1 Generation Calls (actual)

| Selection | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| CTH_R1 | 402 | 292 | 405 | 80 |
| CTH_R2 | 414 | 292 | 405 | 80 |
| CTH_R3 | 404 | 292 | 405 | 80 |
| CTH_R4 | 400 | 292 | 405 | 80 |
| CXR_R1 | 416 | 292 | 405 | 80 |
| CXR_R2 | 422 | 292 | 405 | 80 |
| CXR_R3 | 408 | 292 | 405 | 80 |
| CXR_R4 | 422 | 292 | 405 | 80 |
| **Total** | **3,288** | **2,336** | **3,240** | **640** |
| **Avg/selection** | **411** | **292** | **405** | **80** |

#### 6.2 Reflection Calls (actual)

| Selection | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| CTH_R1 | 27 | 25 | 2 | 260 |
| CTH_R2 | 29 | 23 | 2 | 260 |
| CTH_R3 | 34 | 23 | 2 | 260 |
| CTH_R4 | 30 | 22 | 2 | 260 |
| CXR_R1 | 26 | 19 | 2 | 260 |
| CXR_R2 | 27 | 25 | 2 | 260 |
| CXR_R3 | 28 | 25 | 2 | 260 |
| CXR_R4 | 27 | 23 | 2 | 260 |
| **Total** | **228** | **185** | **16** | **2,080** |
| **Avg/selection** | **28.5** | **23.1** | **2** | **260** |

#### 6.3 Reflection API Cost USD (actual billed)

| Selection | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| CTH_R1 | $0.1214 | $0.0976 | $0.0030 | $1.4210 |
| CTH_R2 | $0.1060 | $0.0725 | $0.0024 | $1.1213 |
| CTH_R3 | $0.1718 | $0.0746 | $0.0023 | $1.0622 |
| CTH_R4 | $0.1522 | $0.0773 | $0.0028 | $1.3042 |
| CXR_R1 | $0.1114 | $0.0579 | $0.0027 | $1.2698 |
| CXR_R2 | $0.1359 | $0.0753 | $0.0023 | $1.1443 |
| CXR_R3 | $0.1385 | $0.0762 | $0.0022 | $0.9433 |
| CXR_R4 | $0.1748 | $0.0708 | $0.0023 | $1.0181 |
| **Total** | **$1.1120** | **$0.6022** | **$0.0200** | **$9.2844** |
| **Avg/selection** | **$0.1390** | **$0.0753** | **$0.0025** | **$1.1606** |

#### 6.4 Reflection Tokens — input + output combined (actual)

`(**)` = DSPy tracker did not capture tokens; cost was still billed.  
`(†)` = Token count unreliable — only 4,510 tokens recorded across 28 calls; expected ~50–70k based on other selections; cost of $0.1385 is reliable.

| Selection | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| CTH_R1 | 52,634 | 73,402 | `(**)` | 1,066,539 |
| CTH_R2 | 45,398 | 55,765 | 1,821 | 801,506 |
| CTH_R3 | 74,072 | 54,747 | 1,568 | 743,974 |
| CTH_R4 | 64,332 | 57,230 | 2,112 | 976,310 |
| CXR_R1 | 47,644 | 43,094 | 1,871 | 904,597 |
| CXR_R2 | 57,688 | 57,573 | 1,691 | 793,760 |
| CXR_R3 | `(†)` | 58,028 | 1,507 | 642,304 |
| CXR_R4 | 74,315 | 52,275 | `(**)` | 685,405 |
| **Total (clean sels only)** | **416,083** (7 sels) | **452,114** (8 sels) | **10,570** (6 sels) | **6,614,395** (8 sels) |

#### 6.5 Wall-Clock Time per Selection (minutes)

`(!)` = Outlier — Ollama inference server was likely under load during this run.

| Selection | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| CTH_R1 | 62.8 | 103.9 | 267.6 `(!)` | 53.7 |
| CTH_R2 | 45.6 | 41.2 | 130.7 | 38.6 |
| CTH_R3 | 55.2 | 48.0 | 103.0 | 35.1 |
| CTH_R4 | 52.5 | 58.9 | 133.6 | 52.9 |
| CXR_R1 | 58.8 | 47.4 | 115.3 | 56.6 |
| CXR_R2 | 52.7 | 41.3 | 111.1 | 37.8 |
| CXR_R3 | 78.8 | 43.0 | 100.7 | 27.5 |
| CXR_R4 | 88.5 | 48.9 | 58.3 | 32.6 |
| **Total** | **8.25 h** | **7.21 h** | **17.00 h** | **5.58 h** |
| **Avg/sel (excl. outlier)** | **62.1 min** | **53.6 min** | **107.6 min** | **41.8 min** |

#### 6.6 TextGrad Training-Batch Best ROUGE-L (per selection)

These are the highest batch-average ROUGE-L scores observed at any iteration during training. They are training scores only — not held-out test performance.

| Selection | Best batch ROUGE-L | Best at iteration |
|---|---|---|
| CTH_R1 | 0.5671 | 6 |
| CTH_R2 | 0.5880 | 18 |
| CTH_R3 | 0.6933 | 17 |
| CTH_R4 | 0.5994 | 6 |
| CXR_R1 | 0.5461 | 4 |
| CXR_R2 | 0.5236 | 12 |
| CXR_R3 | 0.4927 | 2 |
| CXR_R4 | 0.6374 | 4 |
| **Mean** | **0.5810** | — |

---

### 7. Token-Level Analysis

#### 7.1 Generation Prompt Tokens (Qwen input, per selection)

| Selection | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| CTH_R1 | 426,570 | 255,130 | 575,266 | 237,475 |
| CTH_R2 | 354,455 | 218,917 | 416,325 | 177,366 |
| CTH_R3 | 446,583 | 193,072 | 315,171 | 182,689 |
| CTH_R4 | 456,489 | 171,405 | 436,973 | 221,545 |
| CXR_R1 | 407,319 | 160,199 | 367,478 | 222,150 |
| CXR_R2 | 463,867 | 176,554 | 343,836 | 182,651 |
| CXR_R3 | 444,395 | 203,257 | 304,331 | 157,004 |
| CXR_R4 | 610,993 | 158,953 | 333,327 | 139,976 |
| **Total** | **3,610,671** | **1,537,487** | **3,092,707** | **1,520,856** |

#### 7.2 Generation Completion Tokens (Qwen output, per selection)

| Selection | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| CTH_R1 | 42,302 | 44,471 | 90,319 | 12,432 |
| CTH_R2 | 30,347 | 15,378 | 56,792 | 8,499 |
| CTH_R3 | 32,370 | 21,866 | 40,591 | 6,271 |
| CTH_R4 | 32,025 | 30,206 | 76,225 | 10,448 |
| CXR_R1 | 42,328 | 22,101 | 61,116 | 7,269 |
| CXR_R2 | 33,630 | 16,865 | 53,703 | 6,570 |
| CXR_R3 | 29,200 | 19,617 | 41,238 | 3,139 |
| CXR_R4 | 30,748 | 22,191 | 50,009 | 7,106 |
| **Total** | **272,950** | **192,695** | **469,993** | **61,734** |

#### 7.3 Generation Total Tokens (prompt + completion)

| Selection | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| CTH_R1 | 468,872 | 299,601 | 665,585 | 249,907 |
| CTH_R2 | 384,802 | 234,295 | 473,117 | 185,865 |
| CTH_R3 | 478,953 | 214,938 | 355,762 | 188,960 |
| CTH_R4 | 488,514 | 201,611 | 513,198 | 231,993 |
| CXR_R1 | 449,647 | 182,300 | 428,594 | 229,419 |
| CXR_R2 | 497,497 | 193,419 | 397,539 | 189,221 |
| CXR_R3 | 473,595 | 222,874 | 345,569 | 160,143 |
| CXR_R4 | 641,741 | 181,144 | 383,336 | 147,082 |
| **Total** | **3,883,621** | **1,730,182** | **3,562,700** | **1,582,590** |
| **Avg/selection** | **485,453** | **216,273** | **445,338** | **197,824** |

#### 7.4 Reflection Prompt Tokens (GPT-5.4-mini input)

| Selection | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| CTH_R1 | 30,784 | 62,045 | `(**)` | 874,133 |
| CTH_R2 | 26,202 | 47,591 | 1,542 | 643,982 |
| CTH_R3 | 43,086 | 45,799 | 1,280 | 602,232 |
| CTH_R4 | 36,616 | 48,057 | 1,783 | 795,944 |
| CXR_R1 | 27,474 | 36,283 | 1,535 | 730,919 |
| CXR_R2 | 32,997 | 49,004 | 1,425 | 633,555 |
| CXR_R3 | `(†)` | 49,315 | 1,213 | 517,055 |
| CXR_R4 | 42,554 | 43,859 | `(**)` | 543,646 |
| **Total (clean)** | **239,713** | **381,953** | **8,778** | **5,341,466** |

#### 7.5 Reflection Completion Tokens (GPT-5.4-mini output)

| Selection | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| CTH_R1 | 21,850 | 11,357 | `(**)` | 192,406 |
| CTH_R2 | 19,196 | 8,174 | 279 | 157,524 |
| CTH_R3 | 30,986 | 8,948 | 288 | 141,742 |
| CTH_R4 | 27,716 | 9,173 | 329 | 180,366 |
| CXR_R1 | 20,170 | 6,811 | 336 | 173,678 |
| CXR_R2 | 24,691 | 8,569 | 266 | 160,205 |
| CXR_R3 | `(†)` | 8,713 | 294 | 125,249 |
| CXR_R4 | 31,761 | 8,416 | `(**)` | 141,759 |
| **Total (clean)** | **176,370** | **70,161** | **1,792** | **1,272,929** |

---

### 8. Generation vs Reflection Token Comparison

#### 8.1 CTH_R1 — direct per-selection comparison

| Optimizer | Gen tokens | Refl tokens | Total tokens | Refl % of total | Refl % of Gen |
|---|---|---|---|---|---|
| MIPROv2 | 665,585 | `(**)` | — | — | ~0% |
| GEPA | 468,872 | 52,634 | 521,506 | 10.1% | **11.2%** |
| SIMBA | 299,601 | 73,402 | 373,003 | 19.7% | **24.5%** |
| TextGrad | 249,907 | 1,066,539 | 1,316,446 | 81.0% | **426.8%** |

#### 8.2 Refl tokens as % of Gen tokens — per selection

| Selection | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| CTH_R1 | 11.2% | 24.5% | `(**)` | 426.8% |
| CTH_R2 | 11.8% | 23.8% | 0.4% | 431.2% |
| CTH_R3 | 15.5% | 25.5% | 0.4% | 393.7% |
| CTH_R4 | 13.2% | 28.4% | 0.4% | 420.8% |
| CXR_R1 | 10.6% | 23.6% | 0.4% | 394.3% |
| CXR_R2 | 11.6% | 29.8% | 0.4% | 419.5% |
| CXR_R3 | `(†)` | 26.0% | 0.4% | 401.1% |
| CXR_R4 | 11.6% | 28.9% | `(**)` | 466.0% |
| **Typical range** | **11–15%** | **24–30%** | **~0.4%** | **394–466%** |

#### 8.3 Aggregate token totals (selections with clean data for both models)

| Optimizer | Clean sels | Total gen tokens | Total refl tokens | Refl/Gen ratio | Refl % of all tokens |
|---|---|---|---|---|---|
| MIPROv2 | 6 of 8 | 2,513,779 | 10,570 | 0.0042× | **0.4%** |
| GEPA | 7 of 8 | 3,410,026 | 416,083 | 0.1220× | **10.9%** |
| SIMBA | 8 of 8 | 1,730,182 | 452,114 | 0.2613× | **20.7%** |
| TextGrad | 8 of 8 | 1,582,590 | 6,614,395 | 4.1795× | **80.7%** |

---

### 9. Summary Statistics

#### 9.1 Full per-optimizer resource summary

| Metric | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| Selections completed | 8 | 8 | 8 | **8** |
| Total gen calls | 3,288 | 2,336 | 3,240 | 640 |
| Total refl calls | 228 | 185 | 16 | 2,080 |
| Avg gen calls/sel | 411 | 292 | 405 | 80 |
| Avg refl calls/sel | 28.5 | 23.1 | 2.0 | 260 |
| Refl:Gen call ratio | 0.069 | 0.079 | 0.005 | **3.250** |
| Total gen tokens | 3,883,621 | 1,730,182 | 3,562,700 | 1,582,590 |
| Total refl tokens | 416,083 | 452,114 | 10,570 | 6,614,395 |
| Refl/Gen token ratio | 0.122× | 0.261× | 0.004× | **4.179×** |
| Total refl cost | $1.112 | $0.602 | $0.020 | $9.284 |
| Avg refl cost/sel | $0.139 | $0.075 | $0.0025 | $1.161 |
| Total wall-clock | 8.25 h | 7.21 h | 17.00 h | 5.58 h |
| Avg wall-clock/sel | 61.9 min | 54.1 min | 127.5 min | 41.8 min |

#### 9.2 Average tokens per call (derived)

| Metric | GEPA | SIMBA | MIPROv2 | TextGrad |
|---|---|---|---|---|
| Avg gen tokens/call | 1,181 | 741 | 1,100 | 2,473 |
| Avg refl tokens/call | 1,825 | 2,444 | 661 | 3,180 |

#### 9.3 Reflection tokens relative to GEPA (CTH_R1)

| Optimizer | Refl tokens (CTH_R1) | Multiple of GEPA |
|---|---|---|
| GEPA | 52,634 | 1.0× |
| SIMBA | 73,402 | 1.4× |
| MIPROv2 | `(**)` | ~0× |
| TextGrad | 1,066,539 | **20.3×** |

---

### 10. Budget Constraint Analysis

#### 10.1 Which axes can be treated as a budget constraint

| Budget axis | Equalizable across all 4? | Verdict |
|---|---|---|
| Generation calls | Partially — GEPA/SIMBA/MIPROv2 are 292–422; TextGrad is 80 | Fair only for DSPy trio |
| Reflection calls | No — means different things per algorithm (gradient vs. proposal) | Not a fair common unit |
| Reflection cost (USD) | Closest to fair — real money, directly measurable, varies 464× by average cost/selection | **Best single budget metric** |
| Reflection tokens | Most precise cost proxy — has tracking bugs in 3 selections | Good if bugs are fixed |
| Wall-clock time | Confounded by local server load (MIPROv2 CTH_R1 = 267 min outlier) | Not stable enough |
| Generation tokens | Valid for local compute comparison — SIMBA lowest, MIPROv2 highest/sel | Good for local compute |

#### 10.2 Two-tier compute framework

**Tier 1 — Generation-heavy, reflection-sparse (DSPy methods: GEPA, SIMBA, MIPROv2):**  
All three operate with reflection tokens at 0.4–10.9% of generation tokens. Generation tokens are the primary compute axis within this tier. SIMBA used the fewest (1.73M total), GEPA was middle (3.88M), MIPROv2 highest (3.56M+ across 8 selections).

**Tier 2 — Reflection-heavy, generation-sparse (TextGrad):**  
TextGrad inverts the ratio — 80.7% of its total tokens come from the reflection model. Across all selections, it used 4.18× more reflection tokens than generation tokens; at CTH_R1 it used 20.3× more reflection tokens than GEPA for the same selection. It must be characterized as a separate compute class.

#### 10.3 Tracking bugs to flag or fix

| Optimizer | Selection | Issue | Impact |
|---|---|---|---|
| MIPROv2 | CTH_R1 | Reflection tokens recorded as 0; cost $0.0030 billed | Reflection token count missing |
| MIPROv2 | CXR_R4 | Reflection tokens recorded as 0; cost $0.0023 billed | Reflection token count missing |
| GEPA | CXR_R3 | 28 reflection calls but only 4,510 tokens recorded (expected ~50–70k) | Token count unreliable; cost $0.1385 reliable |

---

### 11. Key Findings

1. **TextGrad is the only optimizer where reflection tokens exceed generation tokens** (4.18× more refl than gen overall). All DSPy-based methods are generation-dominant (refl 0.4–10.9% of gen).

2. **The reflection:generation call ratio is the single most diagnostic metric:**
   - MIPROv2: 0.005 — uses reflection model almost not at all
   - GEPA: 0.069 — 1 reflection call per ~14 generation calls
   - SIMBA: 0.079 — similar to GEPA
   - TextGrad: 3.250 — 3.25 reflection calls per generation call

3. **Average API cost per selection varies 464×:** MIPROv2 ($0.0025) → TextGrad ($1.1606). This difference is architectural, not configurable from a single shared budget knob.

4. **SIMBA uses the fewest generation tokens total** (1.73M vs 3.88M GEPA, 3.56M+ MIPROv2) while maintaining comparable generation call counts per selection (292 vs 400–422).

5. **MIPROv2 is the slowest in wall-clock time** (avg ~128 min/sel, 17h total for 8 selections) despite minimal reflection API usage. The bottleneck is purely local inference volume.

6. **TextGrad completed all 8 selections** and consistently remained reflection-dominant, with reflection tokens at roughly 394–466% of generation tokens per selection.

7. **No test-set ROUGE-L scores exist** in any summary file for any optimizer. TextGrad logs training-batch ROUGE-L only (mean best batch avg: 0.5810 across selections — not comparable to held-out evaluation).

---

### 12. Data Sources

**Not included in this repository** — these are run logs from the original
working repo, listed here only for provenance of the figures above.

| Optimizer | Primary summary file | Secondary |
|---|---|---|
| GEPA | `gepa_outputs/gepa_run_20260513_210810_summary.json` (CTH_R1–CXR_R2) | `gepa_outputs/gepa_run_20260514_033616_summary.json` (CXR_R3–R4) |
| SIMBA | `simba_outputs/simba_run_20260515_201058_summary.json` (CTH_R2–CXR_R4) | `simba_outputs/simba_run_20260515_143930_summary.json` (CTH_R1) |
| MIPROv2 | `mipro_outputs/mipro_run_20260514_033744_summary.json` (CTH_R1–CXR_R3) | `mipro_outputs/mipro_run_20260515_104248_summary.json` (CXR_R4) |
| TextGrad | `textgrad_outputs/textgrad_run_20260519_082244_summary.json` (CTH_R1–CXR_R4) | `textgrad_outputs/textgrad_run_20260519_080851_summary.json` (test run) |
