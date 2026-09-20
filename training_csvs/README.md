# training_csvs/

**Generated artifact — do not hand-edit.** Regenerate with:

```bash
python3 scripts/build_training_csvs.py
```

This flattens the 8 training JSONL splits under
[`dataset_jsonl/`](../dataset_jsonl/README.md) into one flat CSV per
selection, which is what [`../optimizers/`](../optimizers/README.md)'s
four scripts (`gepa/gepa.py`, `mipro/mipro.py`, `simba/simba.py`,
`textgrad/textgrad.py`) actually read at runtime (`DATASET_ROOT` in each
of those scripts points here).

## Files

One file per selection, 20 rows each:

```
CTH_R1.csv  CTH_R2.csv  CTH_R3.csv  CTH_R4.csv
CXR_R1.csv  CXR_R2.csv  CXR_R3.csv  CXR_R4.csv
```

## Columns

`record_id, modality, radiologist, keywords, report` — a direct CSV
projection of the JSONL fields (see
[`dataset_jsonl/README.md`](../dataset_jsonl/README.md) for field meanings).

## Why this exists as a separate step

The optimizer scripts originally read JSONL directly. This intermediate
CSV step was added to match the actual data-prep workflow used when the
results in `final_outputs/` were produced, and to decouple the optimizer
scripts from JSONL's line-delimited format. All four optimizer scripts
currently train on the **same** 20-row-per-selection data — there is no
per-technique difference in training rows.
