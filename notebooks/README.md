# notebooks/

Google Colab notebooks. **Optional infrastructure** — not required to
reproduce `final_outputs/` or run anything at the repo root locally. See
[`../docs/`](../docs/README.md) for the setup guide matching each one.

## `omni/` — running the Omni pipeline on GPU

| Notebook | Purpose |
|---|---|
| `Omni_Radiology_DeepSeekV4Pro_GREEN_A100.ipynb` | Full single-runtime Omni optimization + GREEN scoring |
| `GREEN_Remote_A100_Secure.ipynb` | Standalone remote GREEN scorer for the hybrid local/Colab setup |
| `GREEN_SCORE_SERVER.ipynb` | GREEN scoring server (matches `radiology_omni/green.py`'s client) |
| `Omni_Phase1_ROUGE_OpenRouter_Colab.ipynb` | Phase-1 ROUGE-only optimization (no GPU/GREEN needed) |
| `Omni_Phase1_GREEN_ROUGE_Rerank_A100.ipynb` | Matched GREEN+ROUGE rerank of saved Phase-1 candidates |

## `metrics/` — scoring notebooks

| Notebook | Purpose |
|---|---|
| `Metric_01_rougeL.ipynb` | ROUGE-L scoring |
| `Metric_04_green.ipynb` | GREEN scoring |
| `Metric_99_merge_rank.ipynb` | Merges per-metric outputs and ranks candidates |

See also `scripts/create_metric_shard_notebooks.py`, which generates
similar per-metric Colab notebooks programmatically (for RadGraph, CRIMSON,
VERT, FineRadScore, GREEN, HeadCT-ONE) rather than by hand.
