#!/usr/bin/env python3
"""Score every model-output CSV in model_outputs/ against ground truth.

Computes ROUGE-L F1, GREEN, RaTEScore, RadGraph F1, and composite
(= (rougeL + GREEN) / 2) for each row, adding <prefix>_<metric> columns
in place, matching the convention already used in Data/omni_medgemma.csv
(e.g. ollama:medgemma1.5:4b_rougeL) and scripts/run_gemini_eval.py.

RaTEScore and RadGraph F1 load large models once and are reused across all
files in this process, rather than reloading per file.

Usage:
    .venv-medgemma-eval/bin/python3 scripts/score_model_outputs.py --green-url "$GREEN_URL"
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any

from rouge_score import rouge_scorer
from tqdm import tqdm

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from radiology_omni.green import BatchGreenClient  # noqa: E402

try:
    from loguru import logger as _loguru_logger

    _loguru_logger.remove()
    _loguru_logger.add(sys.stderr, level="WARNING")
except ImportError:
    pass


# (file, id_field, reference_field, hypothesis_field, metric_prefix)
FILES: list[tuple[str, str, str, str, str]] = [
    ("model_outputs/textgrad_eval240/updated_radiology_prompts_TEXTGRAD_medgemma.csv", "S.No", "Groundtruth", "MedGemma_Output", "medgemma4b"),
    ("model_outputs/textgrad_eval240/updated_radiology_prompts_TEXTGRAD_qwen_eval240.csv", "S.No", "Groundtruth", "Qwen_Output", "qwen"),
    ("model_outputs/textgrad_eval240/updated_radiology_prompts_TEXTGRAD_gemma3_eval240.csv", "S.No", "Groundtruth", "Gemma3_Output", "gemma3"),
    ("model_outputs/textgrad_eval240/updated_radiology_prompts_TEXTGRAD_ministral_eval240.csv", "S.No", "Groundtruth", "Ministral_Output", "ministral"),
    ("model_outputs/textgrad_eval240/updated_radiology_prompts_TEXTGRAD_llama_eval240.csv", "S.No", "Groundtruth", "Llama_Output", "llama"),
    ("model_outputs/omni/omni_medgemma_medgemma4b_new.csv", "S.No", "Ground truth", "medgemma4b_new_output", "medgemma4b_new"),
    ("model_outputs/omni/omni_medgemma_qwen_new.csv", "S.No", "Ground truth", "qwen_new_output", "qwen_new"),
    ("model_outputs/omni/omni_medgemma_gemma3_new.csv", "S.No", "Ground truth", "gemma3_new_output", "gemma3_new"),
    ("model_outputs/omni/omni_medgemma_ministral_new.csv", "S.No", "Ground truth", "ministral_new_output", "ministral_new"),
    ("model_outputs/omni/omni_medgemma_llama_new.csv", "S.No", "Ground truth", "llama_new_output", "llama_new"),
]


def score_file(
    fname: str,
    idf: str,
    reff: str,
    hypf: str,
    prefix: str,
    rouge: rouge_scorer.RougeScorer,
    green_client: BatchGreenClient,
    rate_scorer: Any,
    f1radgraph: Any,
) -> dict[str, float]:
    path = WORKSPACE_ROOT / fname
    with path.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    references = [r[reff] for r in rows]
    hypotheses = [r[hypf] or "" for r in rows]
    safe_hyps = [h if h.strip() else " " for h in hypotheses]

    rouge_scores = [
        rouge.score(ref, hyp)["rougeL"].fmeasure if hyp.strip() else 0.0
        for ref, hyp in zip(references, hypotheses)
    ]

    green_scores: list[float] = []
    for ref, hyp in tqdm(list(zip(references, hypotheses)), desc=f"GREEN[{prefix}]"):
        if not hyp.strip():
            green_scores.append(0.0)
            continue
        try:
            green_scores.append(green_client.score(ref, hyp))
        except Exception as exc:  # noqa: BLE001
            print(f"GREEN failed for {prefix}: {exc}", file=sys.stderr, flush=True)
            green_scores.append(0.0)

    print(f"Scoring RaTEScore[{prefix}]...", flush=True)
    rate_scores = rate_scorer.compute_score(safe_hyps, references)

    print(f"Scoring RadGraph F1[{prefix}]...", flush=True)
    _, radgraph_scores, _, _ = f1radgraph(hyps=safe_hyps, refs=references)

    for c in [
        f"{prefix}_rougeL", f"{prefix}_green", f"{prefix}_composite",
        f"{prefix}_ratescore", f"{prefix}_radgraph_f1",
    ]:
        if c not in fieldnames:
            fieldnames.append(c)

    for i, r in enumerate(rows):
        r[f"{prefix}_rougeL"] = rouge_scores[i]
        r[f"{prefix}_green"] = green_scores[i]
        r[f"{prefix}_composite"] = (rouge_scores[i] + green_scores[i]) / 2
        r[f"{prefix}_ratescore"] = rate_scores[i]
        r[f"{prefix}_radgraph_f1"] = radgraph_scores[i]

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)

    means = {
        "rougeL": sum(rouge_scores) / len(rouge_scores),
        "green": sum(green_scores) / len(green_scores),
        "composite": sum((rouge_scores[i] + green_scores[i]) / 2 for i in range(len(rows))) / len(rows),
        "ratescore": sum(rate_scores) / len(rate_scores),
        "radgraph_f1": sum(radgraph_scores) / len(radgraph_scores),
    }
    return means


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--green-url", default=os.environ.get("GREEN_URL", ""))
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--only", default=None, help="Comma-separated prefixes to restrict scoring to (for reruns).")
    args = parser.parse_args()

    if not args.green_url:
        raise SystemExit("GREEN_URL not set (pass --green-url or export it)")

    targets = FILES
    if args.only:
        wanted = set(args.only.split(","))
        targets = [t for t in FILES if t[4] in wanted]

    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    green_client = BatchGreenClient(base_url=args.green_url, timeout=120.0, retries=2)

    print("Loading RaTEScore model (once, shared across all files)...", flush=True)
    from RaTEScore import RaTEScore

    rate_scorer = RaTEScore(use_gpu=args.use_gpu)

    print("Loading RadGraph F1 model (once, shared across all files)...", flush=True)
    from radgraph import F1RadGraph

    f1radgraph = F1RadGraph(reward_level="partial")

    all_means: dict[str, dict[str, float]] = {}
    for fname, idf, reff, hypf, prefix in targets:
        print(f"\n=== Scoring {fname} [{prefix}] ===", flush=True)
        means = score_file(fname, idf, reff, hypf, prefix, rouge, green_client, rate_scorer, f1radgraph)
        all_means[prefix] = means
        print(f"  {prefix}: {means}")

    print("\n=== Summary (mean scores) ===")
    header = f"{'model':16s}" + "".join(f"{m:>14s}" for m in ["rougeL", "green", "composite", "ratescore", "radgraph_f1"])
    print(header)
    for prefix, means in all_means.items():
        line = f"{prefix:16s}"
        for m in ["rougeL", "green", "composite", "ratescore", "radgraph_f1"]:
            line += f"{means[m]:14.4f}"
        print(line)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
