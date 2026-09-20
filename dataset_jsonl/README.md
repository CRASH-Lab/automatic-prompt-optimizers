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

## Where this data actually comes from

This dataset is generated (not authored) by a separate, upstream
repository: **[CRASH-Lab/medical-doc-to-markdown](https://github.com/CRASH-Lab/medical-doc-to-markdown)**.
That repo takes raw PDF radiology reports and turns them into this
JSONL format through several stages:

```
input/docs/                                    raw PDF radiology reports
  -> scripts/05_structured_hybrid_converter.py  PDF -> Markdown (final approach;
     (or 06_local_qwen_converter.py)            06_local_qwen is the $0 local alternative)
  -> InputOutputSplit/Markdown_combined/{CTH,CXR}/...
  -> InputOutputSplit/markdown_splitter.py       splits each report's markdown into
     (batched via process_all_folders.sh)        separate keywords/report content
  -> InputOutputSplit/combine_csv_reports.py     combines every folder's split CSV
  -> combined_processing_results_<ts>.csv        columns: Category, Radiologist,
                                                  Page_Number, Report_Content,
                                                  Keywords_Content
  -> scripts/clean_csv_columns.py                strips markdown/"Keywords:" labels
                                                  from the keywords column
  -> combined_processing_results_<ts>_cleaned.csv
  -> [manual train/test/radiologist curation —   datasets/ was added as a single
     not a script in that repo]                  commit ("Added datasets"), so this
                                                  split step happened outside git
  -> datasets/{modality}/{split}/{radiologist}/*.csv   columns: Keywords, Report
  -> scripts/07_convert_datasets_csv_to_jsonl.py
  -> dataset_jsonl/{modality}/{split}/{radiologist}/*.jsonl   <- copied byte-for-byte
                                                                  into this repo
```

That upstream repo also has `scripts/08_convert_datasets_csv_to_markdown.py`
(mirrors the same data as human-readable Markdown under `dataset_markdown/`)
and `InputOutputSplit/test_keyword_leakage.py` (a QA check that keyword
content didn't leak into the report text — relevant if you're auditing
data quality upstream of this repo).

**This repo's `dataset_jsonl/` was verified byte-for-byte identical** to
that repo's `dataset_jsonl/` at the time it was copied in. If the upstream
dataset changes, this copy will not automatically follow — treat this as
a pinned snapshot, not a live reference.
