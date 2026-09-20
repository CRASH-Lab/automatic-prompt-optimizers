#!/usr/bin/env python3
"""Run MIPROv2 on the per-selection radiology training CSVs only.

Training data lives in training_csvs/<selection>.csv (one file per
selection, e.g. CTH_R1.csv), generated from dataset_jsonl/ by
scripts/build_training_csvs.py. Run that script first if training_csvs/
is missing or out of date.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import importlib.util
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv:
    load_dotenv()

SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("DSPY_CACHEDIR", str(SCRIPT_DIR / ".dspy_cache"))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("LITELLM_LOG", "ERROR")

removed_script_path = False
if sys.path and Path(sys.path[0] or ".").resolve() == SCRIPT_DIR:
    removed_script_path = True
    sys.path.pop(0)

import dspy
from dspy.teleprompt import MIPROv2
from rouge_score import rouge_scorer

if removed_script_path:
    sys.path.insert(0, str(SCRIPT_DIR))


DATASET_ROOT = Path(__file__).resolve().parents[2] / "training_csvs"
REFLECTION_MODEL = "openrouter/deepseek/deepseek-v4-pro"
GENERATION_MODEL = "openrouter/deepseek/deepseek-v4-pro"
GENERATION_API_BASE = "http://localhost:11434"
OUTPUT_PROGRAM = "optimized_mipro_program.json"
OUTPUT_PROMPT = "optimized_mipro_prompt.txt"
LOG_DIR = Path("mipro_logs")
OUTPUT_DIR = Path("mipro_outputs")
ROUGE_SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


CXR_INSTRUCTIONS = """You are a seasoned radiology reporting assistant specializing in chest imaging.
Generate a clean Chest X-Ray radiology report using the keywords. Return only the final report."""
CTH_INSTRUCTIONS = """You are a seasoned radiology reporting assistant specializing in chest imaging.
Convert the keywords into a structured CT Head radiology report."""
MODALITY_INSTRUCTIONS = {"CXR": CXR_INSTRUCTIONS, "CTH": CTH_INSTRUCTIONS}


def instructions_for_selection(selection: str) -> str:
    modality = selection.split("_", 1)[0]
    try:
        return MODALITY_INSTRUCTIONS[modality]
    except KeyError:
        raise ValueError(
            f"No baseline instructions defined for modality {modality!r} (selection {selection!r})"
        ) from None


class RadiologyReport(dspy.Signature):
    """Unused as-is: ReportGenerator always overrides these instructions via with_instructions()."""

    keywords = dspy.InputField()
    report = dspy.OutputField(desc="The final radiology report only.")


class ReportGenerator(dspy.Module):
    def __init__(self, instructions: str):
        super().__init__()
        self.generate = dspy.Predict(RadiologyReport.with_instructions(instructions))

    def forward(self, keywords):
        return self.generate(keywords=keywords)


def rouge_l_score(reference: str, candidate: str) -> float:
    return ROUGE_SCORER.score(reference, candidate)["rougeL"].fmeasure


def define_mipro(
    openrouter_api_key: str,
    generation_api_base: str = GENERATION_API_BASE,
    generation_model: str = GENERATION_MODEL,
    auto: str | None = None,
    num_candidates: int | None = None,
    max_bootstrapped_demos: int = 3,
    max_labeled_demos: int = 3,
    num_threads: int | None = None,
) -> tuple[MIPROv2, dspy.LM, dspy.LM]:
    generation_lm = dspy.LM(
        model=generation_model,
        api_base=generation_api_base,
        api_key=os.environ.get("GENERATION_API_KEY", "none"),
        temperature=0.0,
        max_tokens=512,
        timeout=120,
        think=False,
        num_predict=512,
        cache=False,
    )
    reflection_lm = dspy.LM(
        REFLECTION_MODEL,
        api_key=openrouter_api_key,
        temperature=1.0,
        max_tokens=32000,
    )
    dspy.configure(lm=generation_lm)

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        return rouge_l_score(gold.report, pred.report)

    if auto is None and num_candidates is None:
        num_candidates = 4

    optimizer = MIPROv2(
        metric=metric,
        prompt_model=reflection_lm,
        task_model=generation_lm,
        auto=auto,
        num_candidates=num_candidates,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=max_labeled_demos,
        num_threads=num_threads,
        track_stats=True,
        log_dir=str(LOG_DIR / "mipro_candidates"),
    )
    return optimizer, generation_lm, reflection_lm


def example_from_row(row: dict) -> dspy.Example:
    return dspy.Example(
        keywords=row["keywords"].strip(),
        report=row["report"].strip(),
    ).with_inputs("keywords")


def load_data_by_selection(dataset_root: Path = DATASET_ROOT) -> dict[str, list[dspy.Example]]:
    train_files = sorted(dataset_root.glob("*.csv"))
    if not train_files:
        raise ValueError(
            f"No training CSVs found under {dataset_root}. "
            "Run scripts/build_training_csvs.py first."
        )

    examples_by_selection: dict[str, list[dspy.Example]] = {}
    for path in train_files:
        selection = path.stem
        examples_by_selection.setdefault(selection, [])
        with path.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                examples_by_selection[selection].append(example_from_row(row))

    return examples_by_selection


def run_mipro(
    examples: list[dspy.Example],
    optimizer: MIPROv2,
    selection: str,
    num_trials: int | None = 24,
    minibatch_size: int = 16,
):
    random.Random(13).shuffle(examples)

    val_examples = min(1000, max(1, int(len(examples) * 0.80)))
    train_examples = len(examples) - val_examples
    logging.info("MIPROv2 examples passed: %s", len(examples))
    logging.info("MIPROv2 valset: not passed; MIPROv2 will split trainset internally")
    logging.info("Expected MIPROv2 internal split: %s train, %s val", train_examples, val_examples)

    optimized_program = optimizer.compile(
        ReportGenerator(instructions_for_selection(selection)),
        trainset=examples,
        num_trials=num_trials,
        minibatch=False,
        minibatch_size=minibatch_size,
        program_aware_proposer=False,
    )
    return optimized_program, {
        "total_examples": len(examples),
        "train_examples": train_examples,
        "val_examples": val_examples,
        "valset_mode": "not_passed_mipro_splits_trainset",
    }


def output_path(base_name: str, selection: str) -> Path:
    stem = Path(base_name).stem
    suffix = Path(base_name).suffix
    return OUTPUT_DIR / selection / f"{stem}_{selection}{suffix}"


def legacy_output_path(base_name: str, selection: str) -> Path:
    stem = Path(base_name).stem
    suffix = Path(base_name).suffix
    return Path(f"{stem}_{selection}{suffix}")


def saved_output_exists(selection: str) -> bool:
    """Return true only for outputs using the current keywords-only schema."""

    for program_path, prompt_path in (
        (output_path(OUTPUT_PROGRAM, selection), output_path(OUTPUT_PROMPT, selection)),
        (legacy_output_path(OUTPUT_PROGRAM, selection), legacy_output_path(OUTPUT_PROMPT, selection)),
    ):
        if not program_path.is_file() or not prompt_path.is_file():
            continue
        try:
            payload = json.loads(program_path.read_text(encoding="utf-8"))
            fields = payload["generate"]["signature"]["fields"]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if not isinstance(fields, list) or not all(isinstance(field, dict) for field in fields):
            continue
        prefixes = [field.get("prefix") for field in fields]
        if prefixes == ["Keywords:", "Report:"]:
            return True
    return False


def predictor_instructions(program) -> dict[str, str]:
    instructions = {}
    for name, predictor in program.named_predictors():
        instructions[name] = predictor.signature.instructions
    return instructions


def best_candidate_instructions(optimized_program) -> dict[str, str]:
    detailed_results = getattr(optimized_program, "detailed_results", None)
    best_candidate = getattr(detailed_results, "best_candidate", None)

    if isinstance(best_candidate, dict):
        return best_candidate

    if best_candidate is not None and hasattr(best_candidate, "named_predictors"):
        return predictor_instructions(best_candidate)

    return predictor_instructions(optimized_program)


def save_output(optimized_program, selection: str) -> None:
    program_path = output_path(OUTPUT_PROGRAM, selection)
    prompt_path = output_path(OUTPUT_PROMPT, selection)
    program_path.parent.mkdir(parents=True, exist_ok=True)

    optimized_program.save(str(program_path))
    instructions_by_predictor = best_candidate_instructions(optimized_program)
    if instructions_by_predictor:
        program_json = json.loads(Path(program_path).read_text(encoding="utf-8"))
        for name, instructions in instructions_by_predictor.items():
            if name in program_json:
                program_json[name]["signature"]["instructions"] = instructions
        Path(program_path).write_text(json.dumps(program_json, indent=2), encoding="utf-8")

    prompt_lines = []
    for name, predictor in optimized_program.named_predictors():
        prompt_lines.append(f"# {name}")
        prompt_lines.append(instructions_by_predictor.get(name, predictor.signature.instructions))
        prompt_lines.append("")

    Path(prompt_path).write_text("\n".join(prompt_lines), encoding="utf-8")
    print(f"Saved {program_path}")
    print(f"Saved {prompt_path}")


def setup_run_logging() -> tuple[Path, Path, Path]:
    LOG_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    text_log_path = LOG_DIR / f"mipro_run_{run_id}.log"
    summary_path = LOG_DIR / f"mipro_run_{run_id}_summary.json"
    output_summary_path = OUTPUT_DIR / f"mipro_run_{run_id}_summary.json"

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.INFO)

    file_handler = logging.FileHandler(text_log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root_logger.addHandler(console_handler)

    root_logger.info("Writing run log to %s", text_log_path)
    return text_log_path, summary_path, output_summary_path


def write_run_summary(run_summary: dict, *paths: Path) -> None:
    summary_text = json.dumps(run_summary, indent=2)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(summary_text, encoding="utf-8")


def number_or_zero(value) -> int | float:
    return value if isinstance(value, int | float) else 0


def summarize_usage_entries(entries: list[dict]) -> dict:
    totals: dict[str, int | float] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    for entry in entries:
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            totals[key] += number_or_zero(entry.get(key))
    return {"requests": len(entries), **totals}


def usage_tracker_report(usage_tracker) -> dict:
    report = {}
    for model, entries in usage_tracker.usage_data.items():
        report[model] = summarize_usage_entries(entries)
    return report


def lm_history_report(model: dspy.LM) -> dict:
    entries = []
    for item in getattr(model, "history", []):
        usage = item.get("usage", {})
        entries.append(
            {
                "timestamp": item.get("timestamp"),
                "model": item.get("model"),
                "response_model": item.get("response_model"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
                "cost": item.get("cost"),
            }
        )

    totals = summarize_usage_entries(entries)
    totals["cost"] = sum(number_or_zero(entry.get("cost")) for entry in entries)
    return {"summary": totals, "entries": entries}


def save_selection_usage_log(selection: str, generation_lm: dspy.LM, reflection_lm: dspy.LM, usage_tracker) -> Path:
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"mipro_usage_{selection}.jsonl"
    with path.open("w", encoding="utf-8") as file:
        for model, entries in usage_tracker.usage_data.items():
            for entry in entries:
                file.write(
                    json.dumps(
                        {
                            "selection": selection,
                            "source": "dspy_usage_tracker",
                            "model": model,
                            "usage": entry,
                        }
                    )
                    + "\n"
                )
        for role, model in (("generation", generation_lm), ("reflection", reflection_lm)):
            for entry in lm_history_report(model)["entries"]:
                file.write(
                    json.dumps({"selection": selection, "source": "lm_history", "role": role, **entry}) + "\n"
                )
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MIPROv2 on radiology JSONL data.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only load and validate data; do not call the model or run MIPROv2.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Use only the first N loaded examples per selection.",
    )
    parser.add_argument(
        "--selections",
        nargs="+",
        help="Run only these selection names, e.g. CXR_R3 CXR_R4.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip selections that already have saved prompt and program outputs.",
    )
    parser.add_argument(
        "--num-trials",
        type=int,
        default=None,
        help="Number of MIPROv2 optimization trials. Only valid when --auto none.",
    )
    parser.add_argument(
        "--max-metric-calls",
        type=int,
        default=None,
        help="Deprecated alias for --num-trials when --auto none.",
    )
    parser.add_argument(
        "--auto",
        choices=("light", "medium", "heavy", "none"),
        default="none",
        help="MIPROv2 automatic run budget. Use 'none' with --num-trials and --num-candidates for manual budget.",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=None,
        help="Number of MIPROv2 prompt/demo candidates. Only valid when --auto none.",
    )
    parser.add_argument(
        "--max-bootstrapped-demos",
        type=int,
        default=3,
        help="Maximum bootstrapped demos for MIPROv2.",
    )
    parser.add_argument(
        "--max-labeled-demos",
        type=int,
        default=3,
        help="Maximum labeled demos for MIPROv2.",
    )
    parser.add_argument(
        "--minibatch-size",
        type=int,
        default=16,
        help="MIPROv2 minibatch size.",
    )
    parser.add_argument(
        "--skip-save",
        action="store_true",
        help="Run optimization without writing output files.",
    )
    parser.add_argument(
        "--generation-api-base",
        default=os.environ.get("GENERATION_API_BASE", GENERATION_API_BASE),
        help="Base URL of the OpenAI-compatible Qwen server (e.g. http://localhost:8000/v1).",
    )
    parser.add_argument(
        "--generation-model",
        default=os.environ.get("GENERATION_MODEL", GENERATION_MODEL),
        help="Model name as reported by the generation server.",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=None,
        help="Number of parallel MIPROv2 evaluation threads.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    text_log_path, summary_path, output_summary_path = setup_run_logging()
    args = parse_args()
    print(f"Detailed live log: {text_log_path}")
    print(f"Watch it with: tail -f {text_log_path}")
    data_by_selection = load_data_by_selection()
    if args.limit is not None and args.limit < 2:
        raise ValueError("--limit must be at least 2")

    for selection, examples in data_by_selection.items():
        if args.limit is not None:
            data_by_selection[selection] = examples[: args.limit]

    if args.selections:
        requested = set(args.selections)
        available = set(data_by_selection)
        missing = sorted(requested - available)
        if missing:
            raise ValueError(f"Unknown selections: {missing}. Available selections: {sorted(available)}")
        data_by_selection = {
            selection: examples
            for selection, examples in data_by_selection.items()
            if selection in requested
        }

    if args.skip_existing:
        skipped = [selection for selection in data_by_selection if saved_output_exists(selection)]
        for selection in skipped:
            print(f"Skipping {selection}; saved outputs already exist")
        data_by_selection = {
            selection: examples
            for selection, examples in data_by_selection.items()
            if selection not in skipped
        }

    total_examples = sum(len(examples) for examples in data_by_selection.values())
    print(f"Loaded {total_examples} examples across {len(data_by_selection)} selections")
    for selection, examples in data_by_selection.items():
        print(f"{selection}: {len(examples)} examples")

    if args.dry_run:
        print("Dry run complete; no model calls were made.")
        raise SystemExit(0)

    if importlib.util.find_spec("optuna") is None:
        raise ImportError("MIPROv2 requires optuna. Install it with: .venv/bin/pip install 'dspy[optuna]'")

    run_summary = {
        "started_at": datetime.datetime.now().isoformat(),
        "text_log_path": str(text_log_path),
        "summary_path": str(summary_path),
        "output_summary_path": str(output_summary_path),
        "settings": {
            "dataset_root": str(DATASET_ROOT),
            "generation_model": args.generation_model,
            "generation_api_base": args.generation_api_base,
            "reflection_model": REFLECTION_MODEL,
            "optimizer": "MIPROv2",
            "auto": None if args.auto == "none" else args.auto,
            "num_trials": None,
            "num_candidates": None,
            "max_bootstrapped_demos": args.max_bootstrapped_demos,
            "max_labeled_demos": args.max_labeled_demos,
            "minibatch": False,
            "minibatch_size": args.minibatch_size,
            "program_aware_proposer": False,
            "num_threads": args.num_threads,
            "limit_per_selection": args.limit,
            "requested_selections": args.selections,
            "skip_existing": args.skip_existing,
            "skip_save": args.skip_save,
        },
        "selections": {},
    }

    api_key = os.environ["OPENROUTER_API_KEY"]
    auto = None if args.auto == "none" else args.auto
    num_trials = args.max_metric_calls if args.max_metric_calls is not None else args.num_trials
    num_candidates = args.num_candidates
    if auto is None:
        num_trials = 24 if num_trials is None else num_trials
        num_candidates = 4 if num_candidates is None else num_candidates
    if auto is not None and (args.num_candidates is not None or num_trials is not None):
        raise ValueError("--num-candidates/--num-trials can only be used with --auto none")
    run_summary["settings"]["num_trials"] = num_trials
    run_summary["settings"]["num_candidates"] = num_candidates

    for selection, data in data_by_selection.items():
        print(f"\nOptimizing selection {selection}")
        print(f"Examples: {len(data)} total; MIPROv2 will split internally because no valset is passed")
        logging.info("Starting MIPROv2 optimization for selection %s with %s examples", selection, len(data))
        mipro, generation_lm, reflection_lm = define_mipro(
            api_key,
            generation_api_base=args.generation_api_base,
            generation_model=args.generation_model,
            auto=auto,
            num_candidates=num_candidates,
            max_bootstrapped_demos=args.max_bootstrapped_demos,
            max_labeled_demos=args.max_labeled_demos,
            num_threads=args.num_threads,
        )
        selection_started_at = datetime.datetime.now().isoformat()
        start = time.perf_counter()
        with text_log_path.open("a", encoding="utf-8", buffering=1) as live_log:
            live_log.write(f"\n===== MIPROv2 stdout/stderr for {selection} =====\n")
            with contextlib.redirect_stdout(Tee(sys.stdout, live_log)), contextlib.redirect_stderr(Tee(sys.stderr, live_log)):
                with dspy.track_usage() as usage_tracker:
                    optimized, split_stats = run_mipro(
                        data,
                        mipro,
                        selection,
                        num_trials=num_trials,
                        minibatch_size=args.minibatch_size,
                    )
            live_log.write(f"===== End MIPROv2 stdout/stderr for {selection} =====\n")
        elapsed_seconds = time.perf_counter() - start

        usage_log_path = save_selection_usage_log(selection, generation_lm, reflection_lm, usage_tracker)
        selection_report = {
            "started_at": selection_started_at,
            "finished_at": datetime.datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed_seconds, 3),
            **split_stats,
            "usage_from_tracker": usage_tracker_report(usage_tracker),
            "generation_lm_history": lm_history_report(generation_lm)["summary"],
            "reflection_lm_history": lm_history_report(reflection_lm)["summary"],
            "raw_usage_log_path": str(usage_log_path),
        }

        if not args.skip_save:
            save_output(optimized, selection)
            selection_report["program_path"] = str(output_path(OUTPUT_PROGRAM, selection))
            selection_report["prompt_path"] = str(output_path(OUTPUT_PROMPT, selection))

        run_summary["selections"][selection] = selection_report
        write_run_summary(run_summary, summary_path, output_summary_path)
        logging.info("Finished selection %s in %.3f seconds: %s", selection, elapsed_seconds, selection_report)
        print(f"Finished {selection} in {elapsed_seconds:.1f}s")

    run_summary["finished_at"] = datetime.datetime.now().isoformat()
    write_run_summary(run_summary, summary_path, output_summary_path)
    print(f"\nSaved run log: {text_log_path}")
    print(f"Saved run summary: {summary_path}")
    print(f"Saved output summary: {output_summary_path}")
