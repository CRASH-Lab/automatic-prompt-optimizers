# tests/

Unit tests for `radiology_omni/` and its auditing scripts. Run with:

```bash
pytest tests/
```

| File | Tests | Covers |
|---|---|---|
| `test_radiology_omni_core.py` | 18 | Core config/budget contracts — e.g. the 4M-token campaign default, stage token limits, that the checked-in JSON config matches the runtime configuration |
| `test_radiology_omni_engines.py` | 10 | Engine behavior — work-path confinement, that visible training examples strip routing metadata, OpenRouter tool-loop replay |
| `test_radiology_omni_metrics.py` | — | `radiology_omni/data.py` and `metrics.py` — exact training inventory loading, that test-path access is refused, composite-score definition |
| `test_radiology_omni_pipeline.py` | 22 | End-to-end evaluator behavior — composite evaluator macro-averaging, restart recovery, that the ROUGE evaluator never touches GREEN |
| `test_optimizer_metadata_isolation.py` | 3 | Confirms all four optimizer scripts (`gepa.py`/`mipro.py`/`simba.py`/`textgrad.py`) expose only `keywords` as input to the model — no routing/metadata leakage into the prompt |
| `test_audit_phase1_candidates.py` | 7 | `scripts/audit_phase1_candidates.py` |
| `test_rerank_phase1_composite.py` | 9 | `scripts/rerank_phase1_composite.py` |
