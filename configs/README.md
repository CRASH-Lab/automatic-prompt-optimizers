# configs/

One config: `omni_radiology_deepseek_v4pro_4m_total.json` — consumed by
`radiology_omni/config.py` and `radiology_omni/runner.py`.

- **Model:** DeepSeek-V4-Pro via the base OpenRouter API (no cloud-provider
  markup pricing).
- **Budget:** 4,000,000 tokens for the **entire 8-selection campaign**
  (500,000 tokens per selection, 125,000 per engine stage) — not 4M per
  selection/modality.
- This file is exactly the code's built-in default: loading it produces a
  `PipelineConfig` equal to `PipelineConfig()`, verified by
  `tests/test_radiology_omni_core.py::test_checked_in_json_is_the_exact_runtime_configuration`.
  In other words, running `radiology_omni` with no config override behaves
  identically to passing this file explicitly.

Several provider-specific variants (GMICloud, StreamLake, Novita pricing,
plus an alternate "4M per selection" = 32M total budget scale) existed
here previously, reflecting the original campaign's provider migrations
over time. They were removed since they added no value once the campaign
was complete — everything now runs against base OpenRouter pricing under
this one file.
