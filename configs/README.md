# configs/

JSON configuration files consumed by `radiology_omni/config.py` — model
settings (DeepSeek-V4-Pro via OpenRouter, sampling params, pricing) and
token/cost budgets for the Omni campaign runner (`radiology_omni/runner.py`).

## Naming convention

`omni_radiology_deepseek_v4pro_{provider}_{budget_scale}[_{date}].json`

- **`{provider}`** — which OpenRouter upstream provider's pricing applies:
  default/OpenRouter-direct (no suffix), `gmicloud`, `streamlake`, `novita`.
  Same model, different `input_usd_per_million`/`output_usd_per_million`.
- **`{budget_scale}`** — two different budget interpretations:
  - `_per_selection`: **4,000,000 tokens per selection** (1M per engine
    stage × 3 Phase-1 engines + 1M continuation), so **32,000,000 tokens
    across all 8 selections**.
  - `_total`: **4,000,000 tokens for the entire 8-selection campaign**
    (500k per selection, 125k per engine stage). Do not confuse the two —
    they differ by 8x in total budget despite both being labeled "4M".
- **`{date}`** (optional) — some provider rates changed over time; e.g.
  the two `streamlake_4m_total` files have different
  `input_usd_per_million`/`output_usd_per_million` values because
  StreamLake's pricing changed between the two runs.

## ⚠️ Which one was actually used?

Not clearly recorded in this repo. If you're trying to reproduce or extend
the Omni results in `final_outputs/omni_*.csv`, confirm the exact config
before assuming — don't guess from the filename alone. This is a known
cleanup item: this directory should eventually be trimmed to just the
config that actually produced the checked-in results, with the rest either
removed or clearly archived as historical/exploratory.
