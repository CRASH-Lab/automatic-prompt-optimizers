#!/usr/bin/env python3
"""Paired Omni vs clinician composite comparison, split by modality (CXR/CTH).

For each (model, modality) cell: mean composite for each arm, a paired
Wilcoxon signed-rank test on delta = omni - clinician, a percentage-of-cases
sign check, and a percentile bootstrap CI on the mean delta. Also reports a
pooled-per-modality estimate using a case-clustered bootstrap, since all
models score the same underlying 240 cases per modality pair (resampling
case IDs, not case x model rows, avoids pseudo-replication from that shared
structure).

Usage:
    .venv-omni-test/bin/python3 scripts/paired_stats.py
    .venv-omni-test/bin/python3 scripts/paired_stats.py --bootstrap 20000 --seed 1 --csv results/paired_stats.csv

Requires pandas + scipy in the interpreter (not yet pinned in
requirements-omni-*.txt; install into .venv-omni-test if missing:
`.venv-omni-test/bin/pip install scipy`, pandas is already present there).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
FINAL_OUTPUTS = WORKSPACE_ROOT / "final_outputs"
MODELS = ["gemma", "llama", "medgemma", "ministral", "qwen"]


def modality(subcategory: str) -> str:
    return subcategory.split()[0]  # "CXR R3" -> "CXR"


def bootstrap_ci_mean(deltas: np.ndarray, rng: np.random.Generator, b: int) -> tuple[float, float]:
    n = len(deltas)
    idx = rng.integers(0, n, size=(b, n))
    means = deltas[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m = len(pvals)
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running_max = max(running_max, val)
        adjusted[i] = min(running_max, 1.0)
    return adjusted


def load_pair(model: str) -> pd.DataFrame:
    o = pd.read_csv(FINAL_OUTPUTS / f"omni_{model}.csv")
    c = pd.read_csv(FINAL_OUTPUTS / f"clinician_{model}.csv")
    if not (o["S.No"].values == c["S.No"].values).all():
        raise RuntimeError(f"{model}: omni/clinician rows are not case-aligned by S.No")
    df = pd.DataFrame(
        {
            "S.No": o["S.No"],
            "modality": o["subcategory"].map(modality),
            "omni": o["composite"],
            "clinician": c["composite"],
        }
    )
    df["delta"] = df["omni"] - df["clinician"]
    n_dropped = df["delta"].isna().sum()
    if n_dropped:
        print(f"WARNING: {model}: dropping {n_dropped} case(s) with missing composite", file=sys.stderr)
    return df.dropna(subset=["delta"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bootstrap", type=int, default=10000, help="bootstrap replicate count (default: 10000)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, default=None, help="optional path to write the per-model x modality table")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    per_model_rows = []
    avg_rows = []
    case_level: dict[str, dict] = {"CXR": {}, "CTH": {}}

    for model in MODELS:
        df = load_pair(model)
        for mod, group in df.groupby("modality"):
            avg_rows.append(
                {
                    "modality": mod,
                    "model": model,
                    "n": len(group),
                    "avg_omni_composite": group["omni"].mean(),
                    "avg_clinician_composite": group["clinician"].mean(),
                }
            )
            deltas = group["delta"].to_numpy()
            n = len(deltas)
            mean_d = deltas.mean()
            lo, hi = bootstrap_ci_mean(deltas, rng, args.bootstrap)
            w = stats.wilcoxon(deltas, zero_method="wilcox", alternative="two-sided")
            pct_favor_omni = float((deltas > 0).mean())
            per_model_rows.append(
                {
                    "model": model,
                    "modality": mod,
                    "n": n,
                    "mean_delta": mean_d,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "wilcoxon_stat": w.statistic,
                    "p_value": w.pvalue,
                    "pct_cases_favor_omni": pct_favor_omni,
                }
            )
            for sno, d in zip(group["S.No"], deltas):
                case_level[mod].setdefault(sno, {})[model] = d

    table = pd.DataFrame(per_model_rows)
    table["p_holm"] = holm_bonferroni(table["p_value"].tolist())
    table = table.sort_values(["modality", "model"]).reset_index(drop=True)

    avg_table = pd.DataFrame(avg_rows).sort_values(["modality", "model"]).reset_index(drop=True)

    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    print("=== Average composite score by modality (mean over cases, per model) ===")
    print(avg_table.to_string(index=False))

    print("\n=== Average composite score by modality (pooled across all models) ===")
    pooled_avg = avg_table.groupby("modality")[["avg_omni_composite", "avg_clinician_composite"]].mean()
    print(pooled_avg.to_string())

    print("\n=== Per model x modality (paired Wilcoxon on composite delta = Omni - Clinician) ===")
    print(
        table[
            [
                "modality",
                "model",
                "n",
                "mean_delta",
                "ci_lo",
                "ci_hi",
                "p_value",
                "p_holm",
                "pct_cases_favor_omni",
            ]
        ].to_string(index=False)
    )

    print("\n=== Pooled per modality (case-clustered bootstrap across all models) ===")
    for mod in ["CXR", "CTH"]:
        cases = case_level[mod]
        case_ids = list(cases.keys())
        n_cases = len(case_ids)

        def replicate_mean(sample_case_ids) -> float:
            model_means = []
            for model in MODELS:
                vals = [cases[cid][model] for cid in sample_case_ids if model in cases[cid]]
                if vals:
                    model_means.append(np.mean(vals))
            return float(np.mean(model_means))

        observed = replicate_mean(case_ids)
        boot_means = np.array(
            [replicate_mean(list(rng.choice(case_ids, size=n_cases, replace=True))) for _ in range(args.bootstrap)]
        )
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        # Two-sided bootstrap p-value: proportion of the (case-clustered) bootstrap
        # distribution on the far side of 0 from the observed mean, doubled. This
        # substitutes for Wilcoxon here because the per-model deltas being pooled
        # are not independent (same 240 cases, 5 correlated deltas each), so a
        # signed-rank test on the naive pooled rows would pseudo-replicate.
        p_boot = 2 * min((boot_means <= 0).mean(), (boot_means >= 0).mean())
        p_boot = min(p_boot, 1.0)
        pooled_pct_favor = float(table.loc[table["modality"] == mod, "pct_cases_favor_omni"].mean())
        print(
            f"{mod}: n_cases={n_cases}  mean_delta={observed:.4f}  95% CI=[{lo:.4f}, {hi:.4f}]  "
            f"p_boot={p_boot:.4f}  pct_cases_favor_omni(mean across models)={pooled_pct_favor:.4f}"
        )

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.csv, index=False)
        print(f"\nWrote {args.csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
