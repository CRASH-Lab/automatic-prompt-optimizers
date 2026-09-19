"""OpenRouter-native Meta-Harness engine for prompt evolution.

The Python harness owns the outer loop and frontier.  A fresh model
conversation proposes up to three prompt artifacts in each iteration, exactly
separating agent proposal from deterministic evaluation and selection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .openrouter_agent import (
    CandidateEvaluator,
    EngineResult,
    OpenRouterClientProtocol,
    ToolExecutionError,
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    candidate_digest,
    ensure_candidate,
    extract_per_example_scores,
    invoke_evaluator,
    is_budget_exception,
    ledger_exhausted,
    load_json,
    resolve_work_path,
    run_tool_agent,
    tool_schema,
    visible_training_examples,
)


class MetaHarnessEngine:
    """Agent-proposer evolution with a persistent overall/Pareto frontier."""

    name = "meta_harness_openrouter"

    def __init__(
        self,
        *,
        client: OpenRouterClientProtocol,
        evaluator: CandidateEvaluator,
        ledger: Any,
        workdir: str | Path,
        max_evals: int = 100,
        max_iterations: int = 100,
        no_progress_limit: int | None = None,
        max_agent_turns: int = 8,
        max_output_tokens: int = 32_768,
        max_candidates_per_iteration: int = 3,
        resume: bool = False,
    ) -> None:
        limits = (
            max_evals,
            max_iterations,
            max_agent_turns,
            max_output_tokens,
            max_candidates_per_iteration,
        )
        if min(limits) <= 0:
            raise ValueError("all Meta-Harness limits must be positive")
        if no_progress_limit is not None and no_progress_limit <= 0:
            raise ValueError("no_progress_limit must be positive when enabled")
        if max_candidates_per_iteration > 3:
            raise ValueError("Meta-Harness supports at most three candidates per iteration")
        self.client = client
        self.evaluator = evaluator
        self.ledger = ledger
        self.workdir = Path(workdir)
        self.max_evals = max_evals
        self.max_iterations = max_iterations
        self.no_progress_limit = no_progress_limit
        self.max_agent_turns = max_agent_turns
        self.max_output_tokens = max_output_tokens
        self.max_candidates_per_iteration = max_candidates_per_iteration
        self.resume = resume

    @property
    def _frontier_path(self) -> Path:
        return self.workdir / "state" / "frontier.json"

    def _prepare_directory(self) -> None:
        if self.workdir.exists() and any(self.workdir.iterdir()) and not self.resume:
            raise FileExistsError(
                f"Meta-Harness work directory is not empty: {self.workdir}; "
                "pass resume=True to continue it"
            )
        for relative in ("agents", "scratch", "state"):
            (self.workdir / relative).mkdir(parents=True, exist_ok=True)

    def _save_frontier(self, frontier: dict[str, Any]) -> None:
        atomic_write_json(self._frontier_path, frontier)

    def _full_evaluation_units(self) -> int:
        selection = getattr(self.evaluator, "selection", None)
        examples = getattr(selection, "examples", None)
        return len(examples) if examples else 1

    @staticmethod
    def _update_frontier(
        frontier: dict[str, Any],
        *,
        candidate: str,
        score: float,
        info: Mapping[str, Any],
        candidate_path: str,
    ) -> dict[str, Any]:
        previous = float(frontier["best_score"])
        overall_improved = score > previous
        if overall_improved:
            frontier["best_score"] = score
            frontier["best_candidate"] = candidate
            frontier["best_candidate_path"] = candidate_path

        example_improvements: list[str] = []
        per_example = extract_per_example_scores(info)
        for example_id, example_score in per_example.items():
            incumbent = frontier["per_example"].get(example_id)
            if incumbent is None or example_score > float(incumbent["score"]):
                frontier["per_example"][example_id] = {
                    "score": example_score,
                    "candidate": candidate,
                    "candidate_path": candidate_path,
                }
                example_improvements.append(example_id)
        return {
            "overall_improved": overall_improved,
            "previous_best_score": previous,
            "best_score": float(frontier["best_score"]),
            "per_example_improvements": example_improvements,
        }

    def _evaluate_pending(self, frontier: dict[str, Any], pending_path: Path) -> bool:
        pending = load_json(pending_path)
        if not isinstance(pending, dict) or not isinstance(pending.get("candidates"), list):
            raise ValueError(f"malformed pending evaluation file: {pending_path}")
        improved = False
        for row in pending["candidates"]:
            if row.get("status") == "complete":
                improved = improved or bool(row.get("frontier_update", {}).get("overall_improved"))
                continue
            if int(frontier["evaluations"]) + self._full_evaluation_units() > self.max_evals:
                row["status"] = "not_run_eval_limit"
                atomic_write_json(pending_path, pending)
                continue
            candidate_path = resolve_work_path(self.workdir, str(row.get("path", "")))
            if not candidate_path.is_file():
                raise ValueError(f"pending candidate file is missing: {candidate_path}")
            candidate = ensure_candidate(candidate_path.read_text(encoding="utf-8"))
            if candidate_digest(candidate) != row.get("candidate_sha256"):
                raise ValueError(f"pending candidate changed after submission: {candidate_path}")
            score, info = invoke_evaluator(self.evaluator, candidate)
            units = int(info.get("num_examples", 1))
            frontier["evaluations"] = int(frontier["evaluations"]) + units
            update = self._update_frontier(
                frontier,
                candidate=candidate,
                score=score,
                info=info,
                candidate_path=str(candidate_path.relative_to(self.workdir.resolve()).as_posix()),
            )
            improved = improved or bool(update["overall_improved"])
            row.update(
                {
                    "status": "complete",
                    "score": score,
                    "info": info,
                    "evaluation_units": units,
                    "frontier_update": update,
                }
            )
            append_jsonl(
                self.workdir / "eval_traces.jsonl",
                {
                    "kind": "proposal",
                    "iteration": pending["iteration"],
                    "candidate_sha256": row["candidate_sha256"],
                    "candidate_path": row["path"],
                    "candidate": candidate,
                    "score": score,
                    "info": info,
                    "frontier_update": update,
                },
            )
            # Persist after every evaluator call so a later crash can resume the
            # iteration without re-running completed candidates.
            self._save_frontier(frontier)
            atomic_write_json(pending_path, pending)
        return improved

    def run(
        self,
        seed_candidate: str,
        *,
        objective: str,
        background: str = "",
    ) -> EngineResult:
        seed_candidate = ensure_candidate(seed_candidate)
        if not objective.strip():
            raise ValueError("objective must not be empty")
        self._prepare_directory()

        frontier = load_json(self._frontier_path)
        if frontier is None:
            task = (
                "# Optimization objective\n\n"
                f"{objective.strip()}\n\n"
                "# Background\n\n"
                f"{background.strip() or 'No additional background supplied.'}\n"
            )
            skill = (
                "# Meta-Harness prompt-evolution rules\n\n"
                "Propose focused radiology instruction revisions. Use evaluation feedback and the "
                "current overall/per-example frontier. Do not generate code, invoke a shell, or alter "
                "the evaluator. Submit no more than three complete prompt candidates per iteration.\n"
            )
            atomic_write_text(self.workdir / "task.md", task)
            atomic_write_text(self.workdir / "skill.md", skill)
            examples = visible_training_examples(self.evaluator)
            if examples:
                train_dir = self.workdir / "train"
                train_dir.mkdir(exist_ok=True)
                for example_id, payload in examples:
                    atomic_write_json(train_dir / f"{example_id}.json", payload)
            baseline_path = self.workdir / "agents" / "baseline.txt"
            atomic_write_text(baseline_path, seed_candidate + "\n")
            baseline_score, baseline_info = invoke_evaluator(self.evaluator, seed_candidate)
            frontier = {
                "version": 1,
                "seed_candidate_sha256": candidate_digest(seed_candidate),
                "best_candidate": seed_candidate,
                "best_score": baseline_score,
                "best_candidate_path": "agents/baseline.txt",
                "per_example": {},
                "evaluations": int(baseline_info.get("num_examples", 1)),
                "iterations": 0,
                "no_progress": 0,
                "stop_reason": None,
            }
            self._update_frontier(
                frontier,
                candidate=seed_candidate,
                score=baseline_score,
                info=baseline_info,
                candidate_path="agents/baseline.txt",
            )
            append_jsonl(
                self.workdir / "eval_traces.jsonl",
                {
                    "kind": "baseline",
                    "iteration": 0,
                    "candidate_sha256": candidate_digest(seed_candidate),
                    "candidate_path": "agents/baseline.txt",
                    "candidate": seed_candidate,
                    "score": baseline_score,
                    "info": baseline_info,
                },
            )
            self._save_frontier(frontier)
        else:
            if not self.resume:
                raise FileExistsError("existing Meta-Harness state requires resume=True")
            if frontier.get("seed_candidate_sha256") != candidate_digest(seed_candidate):
                raise ValueError("resume seed does not match the original Meta-Harness seed")

        # Finish any checkpointed proposal batch before asking the model for a
        # new iteration. This is deterministic and consumes no optimizer call.
        pending_files = sorted((self.workdir / "state").glob("pending_eval_iter*.json"))
        for pending_path in pending_files:
            pending = load_json(pending_path, {})
            improved = any(
                bool(row.get("frontier_update", {}).get("overall_improved"))
                for row in pending.get("candidates", [])
                if isinstance(row, Mapping)
            )
            if any(row.get("status") == "pending" for row in pending.get("candidates", [])):
                improved = self._evaluate_pending(frontier, pending_path) or improved
            if int(pending.get("iteration", 0)) > int(frontier["iterations"]):
                frontier["iterations"] = int(pending["iteration"])
                frontier["no_progress"] = 0 if improved else int(frontier["no_progress"]) + 1
                self._save_frontier(frontier)

        tools = [
            tool_schema(
                "read_file",
                "Read a UTF-8 artifact within the Meta-Harness work directory.",
                {"path": {"type": "string"}},
                ["path"],
            ),
            tool_schema(
                "write_candidate",
                "Submit one complete radiology instruction prompt for this iteration.",
                {
                    "candidate": {"type": "string"},
                    "label": {"type": "string", "description": "Optional short descriptive label."},
                },
                ["candidate"],
            ),
        ]

        stop_reason = "max_iterations"
        while int(frontier["iterations"]) < self.max_iterations:
            if int(frontier["evaluations"]) + self._full_evaluation_units() > self.max_evals:
                stop_reason = "max_evals"
                break
            if self.no_progress_limit is not None and int(frontier["no_progress"]) >= self.no_progress_limit:
                stop_reason = "no_progress"
                break
            if ledger_exhausted(self.ledger):
                stop_reason = "budget_exhausted"
                break

            iteration = int(frontier["iterations"]) + 1
            submitted: list[dict[str, Any]] = []

            def read_file(arguments: dict[str, Any]) -> dict[str, Any]:
                path = resolve_work_path(self.workdir, str(arguments.get("path", "")))
                if not path.is_file():
                    raise ToolExecutionError(f"artifact does not exist: {arguments.get('path')!r}")
                content = path.read_text(encoding="utf-8")
                if len(content) > 100_000:
                    raise ToolExecutionError("artifact is too large to read through the agent tool")
                return {"path": str(path.relative_to(self.workdir.resolve())), "content": content}

            def write_candidate(arguments: dict[str, Any]) -> dict[str, Any]:
                if len(submitted) >= self.max_candidates_per_iteration:
                    raise ToolExecutionError(
                        f"iteration candidate limit is {self.max_candidates_per_iteration}"
                    )
                candidate = ensure_candidate(arguments.get("candidate"))
                digest = candidate_digest(candidate)
                if any(row["candidate_sha256"] == digest for row in submitted):
                    raise ToolExecutionError("duplicate candidate in the same iteration")
                index = len(submitted) + 1
                relative = f"agents/iter_{iteration:04d}_candidate_{index}.txt"
                path = resolve_work_path(self.workdir, relative)
                atomic_write_text(path, candidate + "\n")
                row = {
                    "index": index,
                    "label": str(arguments.get("label", ""))[:200],
                    "path": relative,
                    "candidate_sha256": digest,
                    "status": "pending",
                }
                submitted.append(row)
                return {"path": relative, "candidate_sha256": digest, "accepted": True}

            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": (
                        "You are the proposer inside Meta-Harness. This is a fresh conversation for "
                        "one outer-loop iteration. The Python harness, not you, owns evaluation and "
                        "frontier selection. Read task.md, skill.md, state/frontier.json, and relevant "
                        "eval_traces.jsonl or evolution_summary.jsonl evidence, then use write_candidate "
                        "one to three times. Each candidate must be a complete prompt. You have no "
                        "shell and must not request external access."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Run proposal iteration {iteration}. The current best aggregate evaluator "
                        f"score is {float(frontier['best_score']):.12g}. Submit diverse, evidence-based "
                        "revisions that may improve different examples as well as the overall mean."
                    ),
                },
            ]
            try:
                run_tool_agent(
                    client=self.client,
                    messages=messages,
                    ledger=self.ledger,
                    call_type="optimizer.meta_harness",
                    tools=tools,
                    handlers={"read_file": read_file, "write_candidate": write_candidate},
                    max_tokens=self.max_output_tokens,
                    max_turns=self.max_agent_turns,
                    metadata={"engine": self.name, "iteration": iteration},
                )
            except Exception as exc:
                if is_budget_exception(exc):
                    stop_reason = "budget_exhausted"
                    break
                raise

            pending_path = self.workdir / "state" / f"pending_eval_iter{iteration:04d}.json"
            atomic_write_json(
                pending_path,
                {"version": 1, "iteration": iteration, "candidates": submitted},
            )
            improved = self._evaluate_pending(frontier, pending_path) if submitted else False
            frontier["iterations"] = iteration
            frontier["no_progress"] = 0 if improved else int(frontier["no_progress"]) + 1
            self._save_frontier(frontier)
            append_jsonl(
                self.workdir / "evolution_summary.jsonl",
                {
                    "iteration": iteration,
                    "candidates_submitted": len(submitted),
                    "overall_improved": improved,
                    "best_score": float(frontier["best_score"]),
                    "evaluations": int(frontier["evaluations"]),
                },
            )

        frontier["stop_reason"] = stop_reason
        self._save_frontier(frontier)
        return EngineResult(
            best_candidate=ensure_candidate(frontier["best_candidate"]),
            best_score=float(frontier["best_score"]),
            metadata={
                "engine": self.name,
                "workdir": str(self.workdir),
                "evaluations": int(frontier["evaluations"]),
                "iterations": int(frontier["iterations"]),
                "stop_reason": stop_reason,
                "fresh_conversation_per_iteration": True,
                "per_example_frontier_size": len(frontier["per_example"]),
            },
        )
