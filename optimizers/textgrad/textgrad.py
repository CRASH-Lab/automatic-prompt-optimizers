#!/usr/bin/env python3
"""Run TextGrad prompt optimization on the per-selection radiology training CSVs only.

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
import importlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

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
from rouge_score import rouge_scorer

if removed_script_path:
    sys.path.insert(0, str(SCRIPT_DIR))


DATASET_ROOT = Path(__file__).resolve().parents[2] / "training_csvs"
REFLECTION_MODEL = "openrouter/deepseek/deepseek-v4-pro"
GENERATION_MODEL = "openrouter/deepseek/deepseek-v4-pro"
GENERATION_API_BASE = ""
OUTPUT_PROGRAM = "optimized_textgrad_program.json"
OUTPUT_PROMPT = "optimized_textgrad_prompt.txt"
LOG_DIR = Path("textgrad_logs")
OUTPUT_DIR = Path("textgrad_outputs")
ROUGE_SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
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


GEPA_DEFAULT_MAX_METRIC_CALLS = 400
DEFAULT_TEXTGRAD_ITERATIONS = 10
DEFAULT_TEXTGRAD_BATCH_SIZE = 4
DEFAULT_TEXTGRAD_GRADIENT_MEMORY = 0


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


class DspyEngine:
    """Small TextGrad engine adapter backed by the repo's configured DSPy LMs."""

    def __init__(self, lm: dspy.LM, system_prompt: str | None = None):
        self.lm = lm
        self.system_prompt = system_prompt

    def generate(self, prompt: str, system_prompt: str | None = None, **kwargs) -> str:
        messages = []
        effective_system_prompt = system_prompt or self.system_prompt
        if effective_system_prompt:
            messages.append({"role": "system", "content": effective_system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.lm(messages=messages, **kwargs)
        if isinstance(response, str):
            return response
        if isinstance(response, list):
            return "\n".join(str(item) for item in response)
        return str(response)

    def __call__(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)


class OptimizedTextGradProgram:
    def __init__(self, instructions: str):
        self.instructions = instructions

    def save(self, path: str) -> None:
        payload = {
            "generate": {
                "signature": {
                    "instructions": self.instructions,
                    "fields": [
                        {"prefix": "Keywords:", "description": "${keywords}", "__dspy_field_type": "input"},
                        {
                            "prefix": "Report:",
                            "description": "The final radiology report only.",
                            "__dspy_field_type": "output",
                        },
                    ],
                }
            }
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def import_textgrad():
    """Import the installed textgrad package without this script shadowing it."""
    original_path = list(sys.path)
    try:
        sys.path = [
            path
            for path in sys.path
            if Path(path or ".").resolve() != SCRIPT_DIR
        ]
        return importlib.import_module("textgrad")
    except ModuleNotFoundError as exc:
        if exc.name == "textgrad":
            raise ImportError(
                "TextGrad is not installed in this environment. Install it with: "
                ".venv/bin/pip install textgrad"
            ) from exc
        raise
    finally:
        sys.path = original_path


def variable_value(variable) -> str:
    for attr in ("get_value", "value"):
        candidate = getattr(variable, attr, None)
        if callable(candidate):
            return str(candidate())
        if candidate is not None:
            return str(candidate)
    return str(variable)


def rouge_l_score(reference: str, candidate: str) -> float:
    return ROUGE_SCORER.score(reference, candidate)["rougeL"].fmeasure


def define_textgrad(
    openrouter_api_key: str,
    generation_api_base: str = GENERATION_API_BASE,
    generation_model: str = GENERATION_MODEL,
) -> tuple[dspy.LM, dspy.LM]:
    generation_lm = dspy.LM(
        model=generation_model,
        api_key=openrouter_api_key,
        temperature=0.0,
        max_tokens=512,
        timeout=120,
        cache=False,
    )
    reflection_lm = dspy.LM(
        REFLECTION_MODEL,
        api_key=openrouter_api_key,
        temperature=1.0,
        max_tokens=32000,
    )
    dspy.configure(lm=generation_lm)
    return generation_lm, reflection_lm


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


def generation_prompt(example: dspy.Example) -> str:
    return f"Keywords: {example.keywords}\nReport:"


def loss_instruction(example: dspy.Example, prediction: str, score: float) -> str:
    return f"""You are optimizing a radiology report generation instruction.

The model receives only keywords, then writes the final report.

Gold report:
{example.report}

Current generated report:
{prediction}

Current ROUGE-L F1 score: {score:.4f}

Give concise textual gradient feedback for improving only the instruction prompt. Focus on missing findings, wrong structure, hallucinations, and formatting differences that would improve future reports."""


def estimated_textgrad_request_counts(iterations: int, batch_size: int, num_selections: int) -> dict[str, Any]:
    conceptual_per_selection = iterations * ((2 * batch_size) + 1)
    tracked_per_selection = iterations * ((4 * batch_size) + 1)
    return {
        "per_selection": {
            "conceptual_core_requests": conceptual_per_selection,
            "estimated_tracked_requests": tracked_per_selection,
            "estimated_generation_forward_requests": iterations * batch_size,
            "estimated_reflection_loss_requests": iterations * batch_size,
            "estimated_reflection_backward_requests": iterations * batch_size * 2,
            "estimated_optimizer_step_requests": iterations,
        },
        "total": {
            "conceptual_core_requests": conceptual_per_selection * num_selections,
            "estimated_tracked_requests": tracked_per_selection * num_selections,
            "estimated_generation_forward_requests": iterations * batch_size * num_selections,
            "estimated_reflection_loss_requests": iterations * batch_size * num_selections,
            "estimated_reflection_backward_requests": iterations * batch_size * 2 * num_selections,
            "estimated_optimizer_step_requests": iterations * num_selections,
        },
        "formula": {
            "conceptual_core_requests": "iterations * ((2 * batch_size) + 1)",
            "estimated_tracked_requests": "iterations * ((4 * batch_size) + 1)",
            "gepa_parity_conceptual_example": "iterations=44, batch_size=4 -> 396",
            "gepa_parity_tracked_example": "iterations=23, batch_size=4 -> 391",
            "note": "TextGrad tracked requests include generation, loss evaluation, backward feedback through input/system prompt, and prompt edit calls.",
        },
    }


def build_optimizer(textgrad_module, prompt_variable, optimizer_name: str, gradient_memory: int, engine: DspyEngine):
    optimizer_class = None
    if optimizer_name == "tgd-momentum":
        optimizer_class = getattr(textgrad_module, "TextualGradientDescentwithMomentum", None)
        if optimizer_class is None:
            optimizer_class = getattr(textgrad_module, "TGDWithMomentum", None)
    if optimizer_class is None:
        optimizer_class = getattr(textgrad_module, "TGD", None)
    if optimizer_class is None:
        optimizer_class = getattr(textgrad_module, "TextualGradientDescent", None)
    if optimizer_class is None:
        raise ImportError("Could not find TextGrad TGD/TextualGradientDescent optimizer class.")

    kwargs = {"parameters": [prompt_variable], "engine": engine}
    if gradient_memory > 0:
        kwargs["gradient_memory"] = gradient_memory
    try:
        return optimizer_class(**kwargs)
    except TypeError:
        kwargs.pop("gradient_memory", None)
        return optimizer_class(**kwargs)


def run_textgrad(
    examples: list[dspy.Example],
    generation_lm: dspy.LM,
    reflection_lm: dspy.LM,
    selection: str,
    iterations: int = DEFAULT_TEXTGRAD_ITERATIONS,
    batch_size: int = DEFAULT_TEXTGRAD_BATCH_SIZE,
    optimizer_name: str = "tgd",
    gradient_memory: int = DEFAULT_TEXTGRAD_GRADIENT_MEMORY,
):
    textgrad_module = import_textgrad()
    randomizer = random.Random(13)
    examples = examples[:]
    randomizer.shuffle(examples)

    logging.info("TextGrad trainset: %s", len(examples))
    logging.info("TextGrad valset: not supported; TextGrad optimizes the instruction prompt on train batches")

    reflection_engine = DspyEngine(reflection_lm)
    generation_engine = DspyEngine(generation_lm)

    set_backward_engine = getattr(textgrad_module, "set_backward_engine", None)
    if callable(set_backward_engine):
        set_backward_engine(reflection_engine, override=True)

    prompt_variable = textgrad_module.Variable(
        instructions_for_selection(selection),
        requires_grad=True,
        role_description="radiology report generation instruction prompt",
    )
    model = textgrad_module.BlackboxLLM(generation_engine, system_prompt=prompt_variable)
    optimizer = build_optimizer(textgrad_module, prompt_variable, optimizer_name, gradient_memory, reflection_engine)

    best_prompt = variable_value(prompt_variable)
    best_score = -1.0
    iteration_reports = []

    for iteration in range(1, iterations + 1):
        batch = [examples[(iteration - 1 + offset) % len(examples)] for offset in range(batch_size)]
        iteration_scores = []

        optimizer.zero_grad()
        for example in batch:
            response = model(
                textgrad_module.Variable(
                    generation_prompt(example),
                    requires_grad=False,
                    role_description="radiology report generation input",
                )
            )
            prediction = variable_value(response)
            score = rouge_l_score(example.report, prediction)
            iteration_scores.append(score)

            loss_fn = textgrad_module.TextLoss(loss_instruction(example, prediction, score), engine=reflection_engine)
            loss = loss_fn(response)
            loss.backward()

        optimizer.step()

        avg_score = sum(iteration_scores) / len(iteration_scores)
        current_prompt = variable_value(prompt_variable)
        if avg_score > best_score:
            best_score = avg_score
            best_prompt = current_prompt

        report = {
            "iteration": iteration,
            "batch_size": len(batch),
            "average_rouge_l": avg_score,
            "best_average_rouge_l": best_score,
        }
        iteration_reports.append(report)
        logging.info("TextGrad iteration %s/%s: %s", iteration, iterations, report)

    return OptimizedTextGradProgram(best_prompt), {
        "total_examples": len(examples),
        "train_examples": len(examples),
        "val_examples": None,
        "valset_mode": "not_supported_textgrad_uses_train_batches",
        "best_batch_average_rouge_l": best_score,
        "iterations": iteration_reports,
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


def save_output(optimized_program: OptimizedTextGradProgram, selection: str) -> None:
    program_path = output_path(OUTPUT_PROGRAM, selection)
    prompt_path = output_path(OUTPUT_PROMPT, selection)
    program_path.parent.mkdir(parents=True, exist_ok=True)

    optimized_program.save(str(program_path))
    prompt_path.write_text(f"# generate\n{optimized_program.instructions}\n", encoding="utf-8")
    print(f"Saved {program_path}")
    print(f"Saved {prompt_path}")


def setup_run_logging() -> tuple[Path, Path, Path]:
    LOG_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    text_log_path = LOG_DIR / f"textgrad_run_{run_id}.log"
    summary_path = LOG_DIR / f"textgrad_run_{run_id}_summary.json"
    output_summary_path = OUTPUT_DIR / f"textgrad_run_{run_id}_summary.json"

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
    path = LOG_DIR / f"textgrad_usage_{selection}.jsonl"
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
    parser = argparse.ArgumentParser(description="Run TextGrad on radiology JSONL data.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only load and validate data; do not call the model or run TextGrad.",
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
        "--iterations",
        type=int,
        default=DEFAULT_TEXTGRAD_ITERATIONS,
        help="Number of TextGrad prompt optimization steps.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_TEXTGRAD_BATCH_SIZE,
        help="TextGrad training examples per optimization step.",
    )
    parser.add_argument(
        "--gradient-memory",
        type=int,
        default=DEFAULT_TEXTGRAD_GRADIENT_MEMORY,
        help="TextGrad gradient memory for momentum-style optimizers when supported.",
    )
    parser.add_argument(
        "--optimizer",
        choices=("tgd", "tgd-momentum"),
        default="tgd",
        help="TextGrad textual-gradient optimizer.",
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
        help="Accepted for CLI parity; TextGrad runner executes serially.",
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
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.gradient_memory < 0:
        raise ValueError("--gradient-memory cannot be negative")
    if args.num_threads is not None:
        logging.warning("--num-threads is accepted for CLI parity but TextGrad optimization runs serially")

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

    request_estimate = estimated_textgrad_request_counts(
        args.iterations,
        args.batch_size,
        len(data_by_selection),
    )
    per_selection_estimate = request_estimate["per_selection"]
    total_estimate = request_estimate["total"]
    print(
        "Estimated TextGrad tracked requests per selection: "
        f"{per_selection_estimate['estimated_tracked_requests']} "
        f"({per_selection_estimate['estimated_generation_forward_requests']} generation forward, "
        f"{per_selection_estimate['estimated_reflection_loss_requests']} loss eval, "
        f"{per_selection_estimate['estimated_reflection_backward_requests']} backward, "
        f"{per_selection_estimate['estimated_optimizer_step_requests']} optimizer step)"
    )
    print(
        f"Conceptual TextGrad core requests per selection: {per_selection_estimate['conceptual_core_requests']} "
        f"(formula: iterations * ((2 * batch_size) + 1))"
    )
    print(
        f"Estimated TextGrad tracked requests across {len(data_by_selection)} selections: "
        f"{total_estimate['estimated_tracked_requests']}"
    )
    print(f"GEPA baseline max metric calls per selection: {GEPA_DEFAULT_MAX_METRIC_CALLS}")

    if args.dry_run:
        print("Dry run complete; no model calls were made.")
        raise SystemExit(0)

    try:
        import_textgrad()
    except ImportError as exc:
        raise SystemExit(str(exc)) from exc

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
            "optimizer": "TextGrad",
            "textgrad_optimizer": args.optimizer,
            "iterations": args.iterations,
            "batch_size": args.batch_size,
            "gradient_memory": args.gradient_memory,
            "budget_profile": "lower_cost_than_gepa_400_metric_calls",
            "gepa_baseline_max_metric_calls_per_selection": GEPA_DEFAULT_MAX_METRIC_CALLS,
            "estimated_request_counts": request_estimate,
            "num_threads": args.num_threads,
            "limit_per_selection": args.limit,
            "requested_selections": args.selections,
            "skip_existing": args.skip_existing,
            "skip_save": args.skip_save,
        },
        "selections": {},
    }

    api_key = os.environ["OPENROUTER_API_KEY"]
    for selection, data in data_by_selection.items():
        print(f"\nOptimizing selection {selection}")
        print(f"Examples: {len(data)} train, TextGrad optimizes prompt on train batches")
        logging.info("Starting TextGrad optimization for selection %s with %s examples", selection, len(data))
        generation_lm, reflection_lm = define_textgrad(
            api_key,
            generation_api_base=args.generation_api_base,
            generation_model=args.generation_model,
        )
        selection_started_at = datetime.datetime.now().isoformat()
        start = time.perf_counter()
        with text_log_path.open("a", encoding="utf-8", buffering=1) as live_log:
            live_log.write(f"\n===== TextGrad stdout/stderr for {selection} =====\n")
            with contextlib.redirect_stdout(Tee(sys.stdout, live_log)), contextlib.redirect_stderr(Tee(sys.stderr, live_log)):
                with dspy.track_usage() as usage_tracker:
                    optimized, split_stats = run_textgrad(
                        data,
                        generation_lm,
                        reflection_lm,
                        selection,
                        iterations=args.iterations,
                        batch_size=args.batch_size,
                        optimizer_name=args.optimizer,
                        gradient_memory=args.gradient_memory,
                    )
            live_log.write(f"===== End TextGrad stdout/stderr for {selection} =====\n")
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
