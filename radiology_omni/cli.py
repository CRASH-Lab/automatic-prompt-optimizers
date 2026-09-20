"""Command-line entry points used by the Colab notebook."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

from .config import DEFAULT_SELECTIONS, PipelineConfig
from .green import GREEN_URL_ENV, GreenClient, resolve_green_url, run_green_server
from .runner import OmniRunner, plan_payload


def _common_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workspace-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--selections", nargs="+", choices=DEFAULT_SELECTIONS)
    parser.add_argument(
        "--config",
        type=Path,
        help="Strict PipelineConfig JSON. Defaults to the built-in preregistered settings.",
    )


def _load_config(path: Path | None) -> PipelineConfig:
    if path is None:
        return PipelineConfig()
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("configuration JSON must contain one object")
    return PipelineConfig.from_dict(payload)


def _paid_paths(parser: argparse.ArgumentParser, *, phase1_options: bool) -> None:
    _common_paths(parser)
    parser.add_argument("--output-root", type=Path, required=True)
    if phase1_options:
        parser.add_argument(
            "--serial-phase1",
            action="store_true",
            help="Run the three Phase-1 engines serially to minimize host RAM usage.",
        )
        parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--confirm-paid-run",
        action="store_true",
        help="Required acknowledgement that this command makes paid OpenRouter requests.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="radiology-omni",
        description="Matched-budget GEPA/AutoResearch/Meta-Harness Omni pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="Validate data and print the no-network plan.")
    _common_paths(plan)

    server = subparsers.add_parser(
        "green-server",
        help=(
            "Load GREEN and serve it on a CUDA GPU. If GREEN_API_TOKEN is set, "
            "every endpoint requires that bearer token."
        ),
    )
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8765)
    server.add_argument("--output-dir", type=Path, default=Path("./green_runtime"))
    server.add_argument("--log-level", default="info")

    health = subparsers.add_parser(
        "green-health",
        help="Check a GREEN endpoint, using GREEN_API_TOKEN from the environment when set.",
    )
    health.add_argument(
        "--url",
        default=None,
        help=(
            f"GREEN endpoint URL. Falls back to the {GREEN_URL_ENV} environment "
            "variable, then prompts interactively if neither is set."
        ),
    )

    phase1 = subparsers.add_parser(
        "phase1",
        help="Run only the three optimizers under the per-stage caps in the selected config.",
    )
    _paid_paths(phase1, phase1_options=True)

    phase2 = subparsers.add_parser(
        "phase2",
        help=(
            "Require Phase-1 artifacts plus Colab composite decisions, then run each winner's "
            "fresh 125k-capped continuation."
        ),
    )
    _paid_paths(phase2, phase1_options=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "green-server":
        run_green_server(
            host=args.host,
            port=args.port,
            output_dir=args.output_dir,
            log_level=args.log_level,
        )
        return 0
    if args.command == "green-health":
        result = GreenClient(base_url=resolve_green_url(args.url)).health()
        print(
            json.dumps(
                {
                    "ready": result.ready,
                    "model": result.model,
                    "source_commit": result.source_commit,
                    "contract": result.contract,
                },
                indent=2,
            )
        )
        return 0 if result.ready else 1

    workspace = args.workspace_root.resolve()
    dataset = (args.dataset_root or workspace / "dataset_jsonl").resolve()
    config = _load_config(args.config)
    if args.command == "plan":
        print(
            json.dumps(
                plan_payload(
                    workspace_root=workspace,
                    dataset_root=dataset,
                    selections=args.selections,
                    config=config,
                ),
                indent=2,
            )
        )
        return 0

    if not args.confirm_paid_run:
        raise SystemExit(
            "Refusing paid execution without --confirm-paid-run. Run the `plan` command first."
        )
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit(
            "OPENROUTER_API_KEY is not set; load it from the local environment or Colab Secrets first."
        )
    runner = OmniRunner(
        workspace_root=workspace,
        dataset_root=dataset,
        output_root=args.output_root,
        config=config,
        resume=not getattr(args, "no_resume", False),
        phase1_parallel=not getattr(args, "serial_phase1", False),
    )
    if args.command == "phase1":
        summary = runner.run_phase1(selections=args.selections)
    else:
        summary = runner.run_phase2(selections=args.selections)
    print(json.dumps(summary, indent=2, default=str))
    return 0


__all__ = ["build_parser", "main"]
