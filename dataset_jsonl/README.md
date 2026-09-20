# dataset_jsonl/

Source dataset for the radiology report generation task. This is the
canonical, authoritative data — `training_csvs/` and `final_outputs/` are
both derived from it (directly or indirectly).

## Structure

```
dataset_jsonl/
  CTH/                  # CT Head
    train/R1/R1_train.jsonl   # 20 examples
    train/R2/R2_train.jsonl
    train/R3/R3_train.jsonl
    train/R4/R4_train.jsonl
    test/R1/R1_test.jsonl     # 30 examples (held out)
    test/R2/R2_test.jsonl
    test/R3/R3_test.jsonl
    test/R4/R4_test.jsonl
  CXR/                  # Chest X-ray
    train/R1..R4/...          # same layout
    test/R1..R4/...
```

`R1`–`R4` are "selections" — think of each as an independent radiologist
target/style. A selection is uniquely identified by `{modality}_{radiologist}`,
e.g. `CTH_R1`. There are 8 selections total (2 modalities × 4 radiologists).

## Record schema (one JSON object per line)

```json
{
  "record_id": "cth_train_r1_000001",
  "modality": "CTH",
  "radiologist": "R1",
  "keywords": "Normal study",
  "report": "**NCCT HEAD**\n\n**FINDINGS:**\n..."
}
```

| Field | Meaning |
|---|---|
| `record_id` | Unique ID for the example |
| `modality` | `CTH` or `CXR` |
| `radiologist` | `R1`–`R4` (which selection this belongs to) |
| `keywords` | The dictated findings/keywords — this is the model **input** |
| `report` | The reference/ground-truth report — this is the **target** |

## Train/test contract

- **Train** (20 rows/selection): used to optimize prompts (GEPA, MIPROv2,
  SIMBA, TextGrad, Omni). See `training_csvs/` for the flattened CSV form
  actually consumed by the optimizer scripts.
- **Test** (30 rows/selection, 240 total): held out, never used during
  optimization. This is what `final_outputs/` scores every method against.
  `radiology_omni/data.py` enforces this split in code — it raises
  `TestDataAccessError` if anything under a `test/` path is loaded through
  its training-data API.
