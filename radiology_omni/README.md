# radiology_omni/

Core package implementing **Omni** — the composite prompt-optimization
method compared in `final_outputs/omni_*.csv`. Installed as the
`radiology-omni` project (see `../pyproject.toml`); CLI entry point is
`radiology-omni` → `radiology_omni.cli:main`.

**Important distinction:** this package is *not* the same thing as the
standalone scripts in [`../optimizers/`](../optimizers/README.md)
(`gepa/gepa.py`, `mipro/mipro.py`, `simba/simba.py`, `textgrad/textgrad.py`).
Those four run GEPA/MIPROv2/SIMBA/TextGrad independently via DSPy. Omni
(this package) runs **three** engines per selection — GEPA, AutoResearch,
and Meta-Harness — under a shared token budget, picks the best candidate
by composite score, then runs a Phase 2 continuation of the winner.
`gepa_engine.py` (this package's own, not under `engines/`) is Omni's GEPA
engine adapter, distinct from `../optimizers/gepa/gepa.py`.

## Module map

| Module | Purpose |
|---|---|
| `data.py` | Strict, side-effect-free loading of the 8 training selections from `dataset_jsonl/`. Refuses to load anything under a `test/` path — this is what keeps test data sealed away from optimization. |
| `config.py` | Configuration defaults and validation (token budgets, model choice, etc.) |
| `runner.py` | Orchestrates the full two-phase, eight-selection Omni run |
| `evaluator.py` | Generates reports via OpenRouter and scores them (ROUGE-L, GREEN) |
| `metrics.py` | Metric implementations used to compare optimizer candidates |
| `budget.py` | Thread-safe, persistent token/cost accounting across a run |
| `checkpoint.py` | Atomic JSON checkpoint primitives so runs are resumable |
| `openrouter.py` | Minimal, auditable OpenRouter chat-completions client |
| `green.py` | Local GREEN scoring service + HTTP client |
| `cli.py` | Command-line entry points (also used by the Colab notebooks under `../notebooks/omni/`) |
| `gepa_engine.py` | GEPA engine adapter used as one of Omni's three candidate engines (not under `engines/`, despite the name pattern) |
| `engines/autoresearch.py` | AutoResearch engine (OpenRouter-native) |
| `engines/meta_harness.py` | Meta-Harness engine (OpenRouter-native, prompt evolution) |
| `engines/openrouter_agent.py` | Shared primitives for the OpenRouter-backed engines |

## Tests

See [`../tests/README.md`](../tests/README.md) — `test_radiology_omni_core.py`,
`test_radiology_omni_engines.py`, `test_radiology_omni_metrics.py`, and
`test_radiology_omni_pipeline.py` all exercise this package directly.
