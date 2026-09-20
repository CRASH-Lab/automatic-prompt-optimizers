# optimizers/

Four standalone, independent entry points, one per technique, each in its
own subfolder:

```
optimizers/
  gepa/gepa.py
  mipro/mipro.py
  simba/simba.py
  textgrad/textgrad.py
```

Each runs its technique (via [DSPy](https://github.com/stanfordnlp/dspy)
for GEPA/MIPROv2/SIMBA; a custom loop for TextGrad) independently across
all 8 selections, training on [`../training_csvs/`](../training_csvs/README.md)
(generate that first with `../scripts/build_training_csvs.py` if it's
missing). All four currently train on the **same** 20-row-per-selection
data — there is no per-technique difference in training rows.

```bash
python3 optimizers/gepa/gepa.py
python3 optimizers/mipro/mipro.py
python3 optimizers/simba/simba.py
python3 optimizers/textgrad/textgrad.py
```

**Not the same thing as Omni.** These four scripts run GEPA/MIPROv2/SIMBA/TextGrad
independently and directly. The Omni method compared in
`final_outputs/omni_*.csv` is a separate, composite pipeline (three engines
under a shared budget, picking a winner) implemented in
[`../radiology_omni/`](../radiology_omni/README.md) — see that package's
README for the distinction, including how its `gepa_engine.py` relates to
`gepa/gepa.py` here.

Each script writes its own logs/outputs relative to the current working
directory when run (e.g. `gepa_logs/`, `gepa_outputs/` for GEPA) — not
relative to this folder.
