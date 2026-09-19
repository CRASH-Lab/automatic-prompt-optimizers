# Omni radiology prompt campaign: complete handoff

> **Historical result notice:** This file documents the completed August 2026
> campaign, which allocated 4M tokens to each of eight selections (up to 32M
> total). It must not be presented as matched to the approximately 4M-total
> standalone-optimizer campaigns. The corrected implementation uses
> `configs/omni_radiology_deepseek_v4pro_gmicloud_4m_total.json`: 125k per
> stage, 500k per selection, and 4M across the complete eight-selection run.

## Status

The full two-phase Omni campaign completed successfully for all eight independent selections: `CTH_R1`–`CTH_R4` and `CXR_R1`–`CXR_R4`.

- Completed selections: **8/8**
- Completed optimizer stages: **32/32**
- Required stage band: **850,000–1,000,000 tokens**
- Stages satisfying the band: **32/32**
- Optimizer-budget accounting: **30,331,129 tokens and $12.4580573998**
- Composite rerank outside optimizer budgets: **721,501 observed OpenRouter tokens and $0.1955928780**, plus a conservative upper bound of **9,253 tokens and $0.0073214154** for three transport-uncertain dispatches
- Conservative all-in OpenRouter accounting: **31,061,883 tokens and $12.6609716932**
- GREEN scoring: **480 local GPU scoring rows**; GPU infrastructure cost and GREEN tokenizer usage were not recorded and are therefore not invented here
- Final winners: **GEPA 6**, **AutoResearch 2**, **Meta-Harness 0**
- Final prompts: **8 nonempty, UTF-8-clean, uniquely hashed prompts**
- Source identity SHA-256: `02bfc10de5747ec20a75393d7e9dfcab800beca1e6f0297c988653a63408c7be`
- Upstream GEPA Omni implementation commit recorded by the run: `e121bfd4762b9c8f32ba4ad12ec3183b79f4f8e1`
- Local verification: **83 tests passed**

The machine-readable source of these numbers is [omni_campaign_stats.json](results/omni_4m_20260805/stats/omni_campaign_stats.json). Exact per-stage and per-call-type tables are also available as [omni_stage_usage.csv](results/omni_4m_20260805/stats/omni_stage_usage.csv), [omni_call_type_usage.csv](results/omni_4m_20260805/stats/omni_call_type_usage.csv), and [omni_composite_scores.csv](results/omni_4m_20260805/stats/omni_composite_scores.csv).

The branch-file checksum snapshot is [OMNI_PUBLICATION_SNAPSHOT.json](results/omni_4m_20260805/OMNI_PUBLICATION_SNAPSHOT.json). It records the relative path, byte count, and SHA-256 digest of every publishable branch file except the manifest itself; the Git commit identifier remains the canonical immutable snapshot after push.

## What was run

Each radiologist target was treated as a completely independent four-stage optimization problem. Tokens were not divided across the eight targets.

```text
same seed prompt
   ├─ Phase 1 GEPA          <= 1M tokens / $0.875
   ├─ Phase 1 AutoResearch  <= 1M tokens / $0.875
   └─ Phase 1 Meta-Harness  <= 1M tokens / $0.875
                  │
                  └─ fresh matched evaluation of all three candidates
                     argmax mean((GREEN + ROUGE-L F1) / 2)
                                      │
                                      └─ fresh Phase 2 instance of the winning engine
                                         <= 1M tokens / $0.875
```

Therefore, one selection had a hard optimizer ceiling of **4,000,000 tokens and $3.50**: three independent 1M-token Phase 1 engines plus one 1M-token continuation. The composite vote was intentionally performed between the two phases and reported separately, matching `optimize_vote` semantics rather than silently consuming one engine's budget.

Phase 2 did not always use GEPA. It used a fresh instance of whichever Phase 1 engine won the composite vote. That produced six GEPA continuations and two AutoResearch continuations in this campaign.

## Fixed model and sampling configuration

The exact executed configuration is [omni_radiology_deepseek_v4pro_gmicloud_4m_per_selection.json](configs/omni_radiology_deepseek_v4pro_gmicloud_4m_per_selection.json).

| Setting | Value |
|---|---:|
| Model | `deepseek/deepseek-v4-pro` |
| API/router | OpenRouter-compatible API |
| Pinned provider | `GMICloud` |
| Provider fallbacks | disabled |
| Required-parameter enforcement | enabled |
| Temperature | `0.7` |
| Top-p | `0.9` |
| Proposer reasoning effort | `high` |
| Report reasoning effort | `none` |
| Proposer maximum output | `32,768` tokens |
| Report maximum output | `512` tokens |
| Required context window | `1,048,576` tokens |
| Input price registered at run time | `$0.6786 / 1M` tokens |
| Output price registered at run time | `$1.3572 / 1M` tokens |
| Per-stage token cap | `1,000,000` |
| Per-stage USD cap | `$0.875` |
| Required minimum per completed stage | `850,000` tokens |
| Per-selection optimizer cap | `4,000,000` tokens / `$3.50` |
| Random seed | `20260801` |

Provider preflight pinned the route, context, supported parameters, and live pricing. Successful-call cost values came from OpenRouter's exact `usage.cost`. Calls whose responses could not be proven after transport or recovery failure were charged conservatively at their preregistered reservation upper bound.

## Metrics and winner equation

Inside every optimizer stage, candidate search used mean stemmed ROUGE-L F1:

```text
optimization_score(candidate) = mean_i(ROUGE_L_F1(candidate_i, reference_i))
```

GREEN was not called inside the three Phase 1 optimization loops. After Phase 1, each saved candidate generated fresh reports on the same 20 matched records. Every generated report received both GREEN and stemmed ROUGE-L F1. The winning engine was:

```text
winner = argmax_engine mean_i((GREEN_i + ROUGE_L_F1_i) / 2)
```

Tie order was fixed as `gepa`, `autoresearch`, `meta_harness`. No tie affected these results. The selected candidate then seeded a **fresh instance of its own winning engine** for Phase 2.

## Phase totals

Cached tokens are a subset of prompt tokens. Reasoning tokens are a subset of completion tokens. They are shown for auditing and must not be added to the provider total a second time.

| Scope | Stages | Charged tokens | Charged USD | Ledger-completed calls | Forfeited calls | Prompt tokens | Completion tokens | Cached tokens | Reasoning tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 / AutoResearch | 8 | 7,246,258 | $2.5516977330 | 1,775 | 23 | 5,911,922 | 443,303 | 4,651,264 | 159,955 |
| Phase 1 / GEPA | 8 | 7,917,964 | $4.4224635702 | 3,811 | 21 | 5,468,668 | 1,959,631 | 3,959,296 | 1,268,741 |
| Phase 1 / Meta-Harness | 8 | 7,466,582 | $2.4785733804 | 2,664 | 18 | 6,711,327 | 502,208 | 4,824,320 | 143,115 |
| Phase 1 subtotal | 24 | 22,630,804 | $9.4527346836 | 8,250 | 62 | 18,091,917 | 2,905,142 | 13,434,880 | 1,571,811 |
| Phase 2 / AutoResearch | 2 | 1,795,292 | $0.3441352048 | 354 | 0 | 1,696,140 | 99,152 | 1,498,880 | 28,633 |
| Phase 2 / GEPA | 6 | 5,905,033 | $2.6611875114 | 1,311 | 21 | 4,343,200 | 861,412 | 3,384,192 | 489,779 |
| Phase 2 subtotal | 8 | 7,700,325 | $3.0053227162 | 1,665 | 21 | 6,039,340 | 960,564 | 4,883,072 | 518,412 |
| **Optimizer total** | **32** | **30,331,129** | **$12.4580573998** | **9,915** | **83** | **24,131,257** | **3,865,706** | **18,317,952** | **2,090,223** |

The optimizer total reconciles exactly as follows:

- Successful/committed accounting: `27,996,963 tokens`, `$10.1666979970`
- Conservative forfeiture accounting: `2,334,166 tokens`, `$2.2913594028`
- Total: `30,331,129 tokens`, `$12.4580573998`
- Finalized optimizer reservations/call attempts: `9,998 = 9,915 completed + 83 forfeited`
- Rolled-back calls: `0`
- Open reservations: `0`

## Per-selection totals and winners

“Optimizer” includes exactly four budgeted stages. “Rerank observed” is the separate 60-report vote for that selection. An all-in value can exceed 4M because the vote is deliberately outside the four-stage optimizer budget.

| Selection | Winner/Phase 2 engine | Optimizer tokens | Optimizer USD | Rerank observed tokens | Rerank observed USD | Unknown-dispatch upper tokens | Unknown-dispatch upper USD | Optimizer + observed rerank | Optimizer + observed USD | Winning composite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CTH_R1 | GEPA | 3,907,529 | $1.4565079364 | 112,485 | $0.0247941184 | 2,652 | $0.0021470904 | 4,020,014 | $1.4813020548 | 0.904090 |
| CTH_R2 | GEPA | 3,766,218 | $1.6396656434 | 68,823 | $0.0209902348 | 3,046 | $0.0024144588 | 3,835,041 | $1.6606558782 | 0.927339 |
| CTH_R3 | GEPA | 3,805,175 | $1.6857907002 | 71,832 | $0.0201527148 | 0 | $0 | 3,877,007 | $1.7059434150 | 0.914689 |
| CTH_R4 | GEPA | 3,856,300 | $1.6015798854 | 112,610 | $0.0280765356 | 0 | $0 | 3,968,910 | $1.6296564210 | 0.874206 |
| CXR_R1 | AutoResearch | 3,762,002 | $1.4861627100 | 80,652 | $0.0188135644 | 0 | $0 | 3,842,654 | $1.5049762744 | 0.888824 |
| CXR_R2 | GEPA | 3,794,764 | $1.9597039014 | 78,439 | $0.0216677444 | 0 | $0 | 3,873,203 | $1.9813716458 | 0.958361 |
| CXR_R3 | GEPA | 3,801,004 | $1.3593045416 | 73,350 | $0.0282830504 | 3,555 | $0.0027598662 | 3,874,354 | $1.3875875920 | 0.947170 |
| CXR_R4 | AutoResearch | 3,638,137 | $1.2693420814 | 123,310 | $0.0328149152 | 0 | $0 | 3,761,447 | $1.3021569966 | 0.956916 |
| **Total** | — | **30,331,129** | **$12.4580573998** | **721,501** | **$0.1955928780** | **9,253** | **$0.0073214154** | **31,052,630** | **$12.6536502778** | — |

Conservative all-in exposure, including all three uncertain rerank dispatches, is `31,061,883 tokens` and `$12.6609716932`.

## Composite candidate results

Each row is based on 20 matched fresh report generations and 20 local GREEN scoring rows.

| Selection | Engine | Winner | Mean GREEN | Mean ROUGE-L F1 | Mean composite | Observed rescore tokens | Observed USD | Unknown upper tokens | Unknown upper USD |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CTH_R1 | AutoResearch | No | 0.893571 | 0.829464 | 0.861518 | 18,113 | $0.0068835328 | 0 | $0 |
| CTH_R1 | GEPA | Yes | 0.897143 | 0.911038 | 0.904090 | 81,074 | $0.0108000408 | 0 | $0 |
| CTH_R1 | Meta-Harness | No | 0.863571 | 0.793991 | 0.828781 | 13,298 | $0.0071105448 | 2,652 | $0.0021470904 |
| CTH_R2 | AutoResearch | No | 0.937302 | 0.879294 | 0.908298 | 13,209 | $0.0059020916 | 3,046 | $0.0024144588 |
| CTH_R2 | GEPA | Yes | 0.942361 | 0.912317 | 0.927339 | 44,098 | $0.0090031196 | 0 | $0 |
| CTH_R2 | Meta-Harness | No | 0.960417 | 0.814466 | 0.887441 | 11,516 | $0.0060850236 | 0 | $0 |
| CTH_R3 | AutoResearch | No | 0.969048 | 0.843403 | 0.906225 | 9,812 | $0.0043919108 | 0 | $0 |
| CTH_R3 | GEPA | Yes | 0.952500 | 0.876879 | 0.914689 | 49,301 | $0.0116144188 | 0 | $0 |
| CTH_R3 | Meta-Harness | No | 0.917500 | 0.726295 | 0.821897 | 12,719 | $0.0041463852 | 0 | $0 |
| CTH_R4 | AutoResearch | No | 0.884544 | 0.782597 | 0.833570 | 11,362 | $0.0070464084 | 0 | $0 |
| CTH_R4 | GEPA | Yes | 0.902096 | 0.846315 | 0.874206 | 65,087 | $0.0113984268 | 0 | $0 |
| CTH_R4 | Meta-Harness | No | 0.894975 | 0.747850 | 0.821412 | 36,161 | $0.0096317004 | 0 | $0 |
| CXR_R1 | AutoResearch | Yes | 0.926389 | 0.851259 | 0.888824 | 34,392 | $0.0058165764 | 0 | $0 |
| CXR_R1 | GEPA | No | 0.907540 | 0.841155 | 0.874347 | 28,136 | $0.0073346916 | 0 | $0 |
| CXR_R1 | Meta-Harness | No | 0.877282 | 0.775964 | 0.826623 | 18,124 | $0.0056622964 | 0 | $0 |
| CXR_R2 | AutoResearch | No | 0.924107 | 0.942396 | 0.933251 | 22,382 | $0.0061789140 | 0 | $0 |
| CXR_R2 | GEPA | Yes | 0.961607 | 0.955115 | 0.958361 | 35,099 | $0.0089995932 | 0 | $0 |
| CXR_R2 | Meta-Harness | No | 0.909028 | 0.887202 | 0.898115 | 20,958 | $0.0064892372 | 0 | $0 |
| CXR_R3 | AutoResearch | No | 0.909048 | 0.839383 | 0.874215 | 13,438 | $0.0051692616 | 3,555 | $0.0027598662 |
| CXR_R3 | GEPA | Yes | 0.945238 | 0.949102 | 0.947170 | 53,023 | $0.0187119600 | 0 | $0 |
| CXR_R3 | Meta-Harness | No | 0.875000 | 0.743149 | 0.809074 | 6,889 | $0.0044018288 | 0 | $0 |
| CXR_R4 | AutoResearch | Yes | 0.954266 | 0.959567 | 0.956916 | 48,417 | $0.0140637240 | 0 | $0 |
| CXR_R4 | GEPA | No | 0.943651 | 0.942307 | 0.942979 | 59,113 | $0.0130763320 | 0 | $0 |
| CXR_R4 | Meta-Harness | No | 0.922421 | 0.881052 | 0.901736 | 15,780 | $0.0056748592 | 0 | $0 |

The rerank therefore made 480 successful OpenRouter report calls plus three transport-uncertain dispatches, and 480 local GREEN scoring calls. The three uncertain reservations are included only as upper bounds.

## All 32 optimizer stages

Calls below are finalized ledger calls. `F` means conservative forfeiture. Every stage has zero rollbacks and zero open reservations.

| Selection | Phase | Engine | Charged tokens | Charged USD | Completed | F | Raw-log missing terminal |
|---|---|---|---:|---:|---:|---:|---:|
| CTH_R1 | Phase 1 | AutoResearch | 981,388 | $0.2938509912 | 212 | 2 | 0 |
| CTH_R1 | Phase 1 | GEPA | 984,313 | $0.5085175056 | 398 | 2 | 0 |
| CTH_R1 | Phase 1 | Meta-Harness | 961,928 | $0.2829888672 | 371 | 6 | 0 |
| CTH_R1 | Phase 2 | GEPA | 979,900 | $0.3711505724 | 188 | 1 | 0 |
| CTH_R2 | Phase 1 | AutoResearch | 863,507 | $0.2360935356 | 266 | 3 | 0 |
| CTH_R2 | Phase 1 | GEPA | 988,054 | $0.5918884920 | 501 | 3 | 1 |
| CTH_R2 | Phase 1 | Meta-Harness | 931,549 | $0.3001309818 | 320 | 5 | 0 |
| CTH_R2 | Phase 2 | GEPA | 983,108 | $0.5115526340 | 206 | 5 | 0 |
| CTH_R3 | Phase 1 | AutoResearch | 884,863 | $0.2428173306 | 255 | 1 | 0 |
| CTH_R3 | Phase 1 | GEPA | 990,218 | $0.5750673552 | 486 | 4 | 0 |
| CTH_R3 | Phase 1 | Meta-Harness | 942,425 | $0.4373513664 | 314 | 3 | 0 |
| CTH_R3 | Phase 2 | GEPA | 987,669 | $0.4305546480 | 271 | 2 | 0 |
| CTH_R4 | Phase 1 | AutoResearch | 896,498 | $0.2335842990 | 251 | 1 | 0 |
| CTH_R4 | Phase 1 | GEPA | 989,896 | $0.6863021100 | 370 | 6 | 0 |
| CTH_R4 | Phase 1 | Meta-Harness | 988,878 | $0.3435206658 | 453 | 1 | 0 |
| CTH_R4 | Phase 2 | GEPA | 981,028 | $0.3381728106 | 205 | 1 | 0 |
| CXR_R1 | Phase 1 | AutoResearch | 905,943 | $0.4800178890 | 165 | 6 | 1 |
| CXR_R1 | Phase 1 | GEPA | 994,459 | $0.5550353094 | 630 | 1 | 0 |
| CXR_R1 | Phase 1 | Meta-Harness | 924,954 | $0.2534014548 | 334 | 0 | 0 |
| CXR_R1 | Phase 2 | AutoResearch | 936,646 | $0.1977080568 | 197 | 0 | 0 |
| CXR_R2 | Phase 1 | AutoResearch | 891,475 | $0.4349253714 | 195 | 3 | 0 |
| CXR_R2 | Phase 1 | GEPA | 987,516 | $0.5467928076 | 496 | 1 | 0 |
| CXR_R2 | Phase 1 | Meta-Harness | 928,867 | $0.3212392872 | 322 | 3 | 0 |
| CXR_R2 | Phase 2 | GEPA | 986,906 | $0.6567464352 | 180 | 9 | 0 |
| CXR_R3 | Phase 1 | AutoResearch | 899,467 | $0.2453333532 | 239 | 3 | 0 |
| CXR_R3 | Phase 1 | GEPA | 988,281 | $0.4660862310 | 472 | 1 | 0 |
| CXR_R3 | Phase 1 | Meta-Harness | 926,834 | $0.2948745462 | 327 | 0 | 0 |
| CXR_R3 | Phase 2 | GEPA | 986,422 | $0.3530104112 | 261 | 3 | 0 |
| CXR_R4 | Phase 1 | AutoResearch | 923,117 | $0.3850749630 | 192 | 4 | 0 |
| CXR_R4 | Phase 1 | GEPA | 995,227 | $0.4927737594 | 458 | 3 | 0 |
| CXR_R4 | Phase 1 | Meta-Harness | 861,147 | $0.2450662110 | 223 | 0 | 0 |
| CXR_R4 | Phase 2 | AutoResearch | 858,646 | $0.1464271480 | 157 | 0 | 0 |

## Exact optimizer call-type accounting

This table is reconciled to the final ledgers, including recovery forfeitures.

| Call type | Reservations | Completed | Forfeited | Completed tokens | Forfeited tokens | Completed USD | Forfeited USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `report_generation` | 8,799 | 8,747 | 52 | 12,582,460 | 326,508 | $3.7116152454 | $0.2396353752 |
| `gepa_reflection` | 243 | 225 | 18 | 2,979,035 | 935,591 | $3.4066753618 | $1.0351466190 |
| `optimizer.autoresearch` | 349 | 339 | 10 | 6,396,783 | 853,546 | $1.4086041936 | $0.8015799636 |
| `optimizer.meta_harness` | 607 | 604 | 3 | 6,038,685 | 218,521 | $1.6398031962 | $0.2149974450 |
| **Total** | **9,998** | **9,915** | **83** | **27,996,963** | **2,334,166** | **$10.1666979970** | **$2.2913594028** |

Adding rerank gives 480 successful report-rescore calls and three extra uncertain dispatches. GREEN adds 480 local logical score calls. Thus the campaign contains:

- `9,998` finalized budgeted optimizer call attempts
- `480` successful out-of-budget OpenRouter rerank report calls
- `3` additional rerank requests with unknown response usage, retained as reservation upper bounds
- `480` local GREEN scoring rows

## Recovery reconciliation

The append-only usage logs preserve what the client observed, while the finalized ledgers are authoritative for budget accounting. Four Phase 1 stages required crash-recovery reconciliation:

| Selection | Engine | Recovery adjustment | Ledger token delta | Ledger USD delta |
|---|---|---|---:|---:|
| CTH_R2 | GEPA | unmatched reflection reservation charged as forfeit | 49,160 | $0.0555963408 |
| CXR_R1 | AutoResearch | unmatched optimizer reservation charged as forfeit | 48,538 | $0.0551742516 |
| CTH_R3 | AutoResearch | observed report response conservatively reclassified to reservation | 988 | $0.0009290034 |
| CXR_R2 | Meta-Harness | observed report response conservatively reclassified to reservation | 4,069 | $0.0035042904 |
| **Total** | — | — | **102,755** | **$0.1152038862** |

Before reconciliation, the append-only logs contain 9,917 committed events, 79 explicit forfeiture events, and two reservations without terminal events. After applying the four documented adjustments, they reconcile exactly to the finalized ledgers: 9,915 completed and 83 forfeited calls. Both raw `usage.jsonl` histories and final `ledger.json` snapshots are included.

## Final prompts

| Selection | Winner | Phase 2 tokens | Total optimizer tokens | Bytes | SHA-256 | Prompt |
|---|---|---:|---:|---:|---|---|
| CTH_R1 | GEPA | 979,900 | 3,907,529 | 19,059 | `e7e4be18dacd2b04c08cccf24a115f096546a515c2dcfca2f712db7b5b0163b8` | [prompt](results/omni_4m_20260805/campaign/CTH_R1/omni_4m_outputs/CTH_R1/optimized_omni_prompt_CTH_R1.txt) |
| CTH_R2 | GEPA | 983,108 | 3,766,218 | 15,832 | `05b8ab7570a9e703ca4c06809514e2720c0451c251f71b6548b2688f8ca98a93` | [prompt](results/omni_4m_20260805/campaign/CTH_R2/omni_4m_outputs/CTH_R2/optimized_omni_prompt_CTH_R2.txt) |
| CTH_R3 | GEPA | 987,669 | 3,805,175 | 11,933 | `f1ba403e19ff71d0e751ed9f049298383dd43865cf136ac3c5248929ec344f68` | [prompt](results/omni_4m_20260805/campaign/CTH_R3/omni_4m_outputs/CTH_R3/optimized_omni_prompt_CTH_R3.txt) |
| CTH_R4 | GEPA | 981,028 | 3,856,300 | 20,688 | `a0c910189a05cb5cfa11a5f402a62f4d9a3377c9f79ec2a8f9384359d1c1cb66` | [prompt](results/omni_4m_20260805/campaign/CTH_R4/omni_4m_outputs/CTH_R4/optimized_omni_prompt_CTH_R4.txt) |
| CXR_R1 | AutoResearch | 936,646 | 3,762,002 | 12,603 | `d72ef150db2c91ec9b3d5134f85a79bca39809f9570203b97ccd3e6f0e5f5ddc` | [prompt](results/omni_4m_20260805/campaign/CXR_R1/omni_4m_outputs/CXR_R1/optimized_omni_prompt_CXR_R1.txt) |
| CXR_R2 | GEPA | 986,906 | 3,794,764 | 12,638 | `d20f0f62f504e4ff7fedcd6b51fb2da17f0d4d60c821df69553cf083d7c782b3` | [prompt](results/omni_4m_20260805/campaign/CXR_R2/omni_4m_outputs/CXR_R2/optimized_omni_prompt_CXR_R2.txt) |
| CXR_R3 | GEPA | 986,422 | 3,801,004 | 12,455 | `fe22b3ca1e275778cf4bcbb373fc5aac77ebd957bc21440c5b42b55b5b096342` | [prompt](results/omni_4m_20260805/campaign/CXR_R3/omni_4m_outputs/CXR_R3/optimized_omni_prompt_CXR_R3.txt) |
| CXR_R4 | AutoResearch | 858,646 | 3,638,137 | 10,328 | `8444f2b965d6e97d42aac10427135691365c09ec5b6a988315414bd820f573c5` | [prompt](results/omni_4m_20260805/campaign/CXR_R4/omni_4m_outputs/CXR_R4/optimized_omni_prompt_CXR_R4.txt) |

## Repository map

The publication keeps the scientifically meaningful intermediate chain without checking in the 13,697-file raw execution cache.

```text
radiology_omni/                          core budgeted Omni implementation
configs/                                 exact and alternate provider configs
scripts/                                 Phase 1, rerank, Phase 2, audit, and stats tools
tests/                                   unit/integration tests
notebooks/omni/                          Colab Phase 1, GREEN rerank, and GREEN server notebooks
notebooks/metrics/                       ROUGE-L, GREEN, and merge/rank metric notebooks
docs/omni/                               operational walkthroughs
dataset_jsonl/                           exact 20-train/30-test datasets used by each selection
results/omni_4m_20260805/
  stats/                                 generated exact accounting tables
  campaign/
    rerank_metadata/                     manifest, audit, provider preflight, winner tables
    <selection>/
      phase1_candidates/<selection>/     all three saved Phase 1 prompts + registry
      composite_decisions/               GREEN/ROUGE winner decision
      stages/phase1/...                   compact result, ledger, usage, audit per engine
      stages/phase2/...                   compact result, ledger, usage, audit for winner
      omni_4m_outputs/<selection>/        final prompt, program JSON, Omni result
      budget_audit.json                   four-stage token/cost validation
      run_manifest.json                   immutable identity/config provenance
      run_summary.json                    final selection summary
```

Included campaign subset: **262 files, 10,615,520 bytes** before the generated publication manifest. It contains all 24 Phase 1 prompts, eight candidate registries, eight composite decisions, eight final prompts and their program/result JSON, every top-level run/audit summary, all 32 final ledgers, all 32 compact stage results, all 32 stage audits, and all 32 append-only usage histories.

Deliberately excluded from Git history:

- 32 repeated `evaluation_examples.jsonl` report payloads
- `engine_state/` iteration caches
- redundant `upstream_output/` copies
- checkpoint marker files
- raw controller transcripts containing machine-specific absolute paths
- virtual environments, Python caches, test scratch directories, and superseded failed campaigns

Those exclusions remove repeated execution/cache material, not phase prompts, decisions, final outputs, usage records, or budget evidence.

## Reproduce and audit

Create a local environment and install the pinned project requirements:

```powershell
python -m venv .venv-omni-local
.\.venv-omni-local\Scripts\python.exe -m pip install -r requirements-omni-local.txt
```

Run tests:

```powershell
.\.venv-omni-local\Scripts\python.exe -m pytest -q tests
```

Regenerate the accounting tables from a complete campaign directory:

```powershell
.\.venv-omni-local\Scripts\python.exe scripts\report_omni_campaign_stats.py `
  --campaign-root <completed-campaign-root> `
  --output-dir <stats-output-directory>
```

The paid controller requires `OPENROUTER_API_KEY` only in the current process and requires the explicit `-ConfirmPaidRun` switch. The secure launchers prompt without serializing the credential. See [OMNI_HYBRID_LOCAL_COLAB.md](docs/omni/OMNI_HYBRID_LOCAL_COLAB.md), [OMNI_PHASE1_GREEN_ROUGE_RERANK.md](docs/omni/OMNI_PHASE1_GREEN_ROUGE_RERANK.md), and the notebooks under [notebooks/omni](notebooks/omni).

## Security and interpretation notes

- No API key is stored in the committed code, prompts, metadata, JSONL usage histories, notebooks, or documentation.
- Response IDs in `usage.jsonl` are provenance identifiers, not credentials.
- The OpenRouter key pasted into the working conversation should still be revoked and replaced because chat exposure itself is sufficient reason to rotate it.
- GREEN calls ran on the Colab GPU server and did not consume OpenRouter tokens. Since GPU runtime billing was not logged, this README reports no fictional GREEN dollar amount.
- The `$3.50` figure was a hard cap per selection, not a spending target. Actual optimizer usage was lower because cached input was inexpensive and stages stopped within the required 850k–1M band.

## Upstream references

- GEPA `optimize_anything` Omni branch: <https://github.com/gepa-ai/gepa/blob/feat/optimize-anything-omni/src/gepa/optimize_anything.py>
- GEPA Omni design article: <https://gepa-ai.github.io/gepa/blog/2026/07/22/optimize-anything-omni/>
- Omni paper supplied for this implementation: <https://arxiv.org/abs/2605.19633>
