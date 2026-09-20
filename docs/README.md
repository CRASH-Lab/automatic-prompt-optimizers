# docs/

Setup documentation for running the Omni pipeline (`radiology_omni/`) on
Google Colab GPU runtimes. **Optional** — none of this is needed to use
`final_outputs/` or run the standalone optimizers in
[`../optimizers/`](../optimizers/README.md), which run locally.

| File | Covers |
|---|---|
| `omni/OMNI_RADIOLOGY_COLAB.md` | Single-notebook Colab setup: GREEN scoring + full optimization run in one A100 GPU runtime, checkpointed to Google Drive |
| `omni/OMNI_HYBRID_LOCAL_COLAB.md` | Hybrid setup: optimization runs locally (laptop-friendly), GREEN scoring offloaded to a Colab A100 |
| `omni/OMNI_PHASE1_ROUGE_COLAB.md` | ROUGE-only Phase-1 protocol (no GREEN/GPU needed) |
| `omni/OMNI_PHASE1_GREEN_ROUGE_RERANK.md` | Matched GREEN+ROUGE reranking of saved Phase-1 candidates |

Each doc links to its corresponding notebook under
[`../notebooks/omni/`](../notebooks/omni/).
