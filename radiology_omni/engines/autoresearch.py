"""OpenRouter-native AutoResearch engine for radiology prompt artifacts.

This keeps AutoResearch's important semantics—a long-lived agent conversation
that owns proposal, evaluation, and selection—without invoking Claude Code or
granting the model a shell.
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
    invoke_evaluator,
    is_budget_exception,
    ledger_exhausted,
    load_json,
    resolve_work_path,
    run_tool_agent,
    tool_schema,
    visible_training_examples,
)


class AutoResearchEngine:
    """A bounded, checkpointed AutoResearch-style prompt optimizer."""

    name = "autoresearch_openrouter"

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
        max_agent_turns: int = 12,
        max_output_tokens: int = 32_768,
        resume: bool = False,
    ) -> None:
        if min(max_evals, max_iterations, max_agent_turns, max_output_tokens) <= 0:
            raise ValueError("all AutoResearch limits must be positive")
        if no_progress_limit is not None and no_progress_limit <= 0:
            raise ValueError("no_progress_limit must be positive when enabled")
        self.client = client
        self.evaluator = evaluator
        self.ledger = ledger
        self.workdir = Path(workdir)
        self.max_evals = max_evals
        self.max_iterations = max_iterations
        self.no_progress_limit = no_progress_limit
        self.max_agent_turns = max_agent_turns
        self.max_output_tokens = max_output_tokens
        self.resume = resume

    @property
    def _state_path(self) -> Path:
        return self.workdir / "state.json"

    @property
    def _messages_path(self) -> Path:
        return self.workdir / "messages.json"

    def _prepare_directory(self) -> None:
        if self.workdir.exists() and any(self.workdir.iterdir()) and not self.resume:
            raise FileExistsError(
                f"AutoResearch work directory is not empty: {self.workdir}; "
                "pass resume=True to continue it"
            )
        self.workdir.mkdir(parents=True, exist_ok=True)
        (self.workdir / "scratch").mkdir(exist_ok=True)

    def _save(self, state: dict[str, Any], messages: list[dict[str, Any]]) -> None:
        atomic_write_json(self._state_path, state)
        atomic_write_json(self._messages_path, messages)

    def _save_state(self, state: dict[str, Any]) -> None:
        """Checkpoint paid evaluation state without an incomplete tool turn.

        ``run_tool_agent`` appends the tool result immediately after a handler
        returns. Saving the conversation from inside a handler would therefore
        persist an assistant tool call without its required tool response.
        """

        atomic_write_json(self._state_path, state)

    @staticmethod
    def _system_message() -> dict[str, str]:
        return {
            "role": "system",
            "content": (
                "You are the AutoResearch optimizer for one radiology-report instruction. "
                "The artifact is prompt text, not Python code. Repeatedly inspect the task, "
                "write a candidate, and evaluate it. The harness automatically retains the "
                "highest full-selection score; keep_candidate can confirm the current best. "
                "Use only the supplied artifact tools. "
                "Never request a shell, network access, or changes outside this work directory."
            ),
        }

    def _materialize_training_examples(self) -> None:
        """Expose the visible training pool, as upstream AutoResearch does."""

        examples = visible_training_examples(self.evaluator)
        if not examples:
            return
        train_dir = self.workdir / "train"
        train_dir.mkdir(exist_ok=True)
        for example_id, payload in examples:
            atomic_write_json(train_dir / f"{example_id}.json", payload)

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

        state = load_json(self._state_path)
        messages = load_json(self._messages_path)
        if state is None:
            program = (
                "# Optimization objective\n\n"
                f"{objective.strip()}\n\n"
                "# Background\n\n"
                f"{background.strip() or 'No additional background supplied.'}\n\n"
                "# Evaluation\n\n"
                "Visible training records are in train/. evaluate_candidate without example_ids "
                "scores the complete training selection and is required before keep_candidate. "
                "Use example_ids only for targeted diagnosis; every scored example consumes one "
                "unit of the fixed evaluation budget.\n"
            )
            atomic_write_text(self.workdir / "program.md", program)
            self._materialize_training_examples()
            atomic_write_text(self.workdir / "candidate.txt", seed_candidate + "\n")
            atomic_write_text(self.workdir / "best_candidate.txt", seed_candidate + "\n")
            baseline_score, baseline_info = invoke_evaluator(self.evaluator, seed_candidate)
            digest = candidate_digest(seed_candidate)
            state = {
                "version": 1,
                "seed_candidate_sha256": digest,
                "best_candidate": seed_candidate,
                "best_score": baseline_score,
                "evaluations": int(baseline_info.get("num_examples", 1)),
                "iterations": 0,
                "no_progress": 0,
                "evaluated": {
                    digest: {
                        "candidate": seed_candidate,
                        "score": baseline_score,
                        "info": baseline_info,
                    }
                },
                "stop_reason": None,
            }
            append_jsonl(
                self.workdir / "evaluations.jsonl",
                {
                    "kind": "baseline",
                    "candidate_sha256": digest,
                    "candidate": seed_candidate,
                    "score": baseline_score,
                    "info": baseline_info,
                },
            )
            messages = [
                self._system_message(),
                {
                    "role": "user",
                    "content": (
                        "Read program.md and evaluations.jsonl, then improve candidate.txt. The "
                        "baseline has already been "
                        f"evaluated with score {baseline_score:.12g}. Preserve clinically safe, "
                        "grounded report-generation behavior while maximizing the evaluator score."
                    ),
                },
            ]
            self._save(state, messages)
        else:
            if not self.resume:
                raise FileExistsError("existing AutoResearch state requires resume=True")
            if not isinstance(messages, list):
                raise ValueError("AutoResearch messages checkpoint is missing or malformed")
            expected_seed = state.get("seed_candidate_sha256")
            if expected_seed is not None and expected_seed != candidate_digest(seed_candidate):
                raise ValueError("resume seed does not match the original AutoResearch seed")
            # A long persistent conversation can become larger than the raw
            # token allowance left in the stage. If that caused the previous
            # budget stop while spendable budget remains, compact only the
            # conversation; the candidate, scores, evaluations, and iteration
            # state remain intact on disk and in ``state``.
            if state.get("stop_reason") == "budget_exhausted" and not ledger_exhausted(self.ledger):
                state["conversation_compactions"] = int(state.get("conversation_compactions", 0)) + 1
                state["stop_reason"] = None
                messages = [
                    self._system_message(),
                    {
                        "role": "user",
                        "content": (
                            "Resume from the durable checkpoint. Read program.md, candidate.txt, "
                            "best_candidate.txt, and evaluations.jsonl before proposing the next "
                            "meaningful revision. Preserve the recorded strict argmax and use the "
                            "remaining stage budget productively."
                        ),
                    },
                ]
                append_jsonl(
                    self.workdir / "evaluations.jsonl",
                    {
                        "kind": "conversation_compaction",
                        "iteration": int(state.get("iterations", 0)) + 1,
                        "compaction": int(state["conversation_compactions"]),
                        "reason": "remaining stage budget could not fit the persisted conversation",
                    },
                )
                self._save(state, messages)

        def read_file(arguments: dict[str, Any]) -> dict[str, Any]:
            path = resolve_work_path(self.workdir, str(arguments.get("path", "")))
            if not path.is_file():
                raise ToolExecutionError(f"artifact does not exist: {arguments.get('path')!r}")
            content = path.read_text(encoding="utf-8")
            if len(content) > 100_000:
                raise ToolExecutionError("artifact is too large to read through the agent tool")
            return {"path": str(path.relative_to(self.workdir.resolve())), "content": content}

        def write_file(arguments: dict[str, Any]) -> dict[str, Any]:
            relative = str(arguments.get("path", ""))
            path = resolve_work_path(self.workdir, relative)
            normalized = path.relative_to(self.workdir.resolve()).as_posix()
            if normalized != "candidate.txt" and not normalized.startswith("scratch/"):
                raise ToolExecutionError("write_file may write only candidate.txt or scratch/*")
            content = arguments.get("content")
            if not isinstance(content, str):
                raise ToolExecutionError("content must be a string")
            if normalized == "candidate.txt":
                content = ensure_candidate(content)
            elif len(content) > 250_000:
                raise ToolExecutionError("scratch artifact exceeds the safety limit")
            atomic_write_text(path, content.rstrip() + "\n")
            return {"path": normalized, "characters": len(content)}

        def candidate_from(arguments: Mapping[str, Any]) -> str:
            supplied = arguments.get("candidate")
            if supplied is not None:
                candidate = ensure_candidate(supplied)
                atomic_write_text(self.workdir / "candidate.txt", candidate + "\n")
                return candidate
            relative = str(arguments.get("path", "candidate.txt"))
            path = resolve_work_path(self.workdir, relative)
            if not path.is_file():
                raise ToolExecutionError(f"candidate artifact does not exist: {relative!r}")
            return ensure_candidate(path.read_text(encoding="utf-8"))

        def evaluate_candidate(arguments: dict[str, Any]) -> dict[str, Any]:
            candidate = candidate_from(arguments)
            digest = candidate_digest(candidate)
            raw_ids = arguments.get("example_ids")
            if raw_ids is not None and (
                not isinstance(raw_ids, list) or not raw_ids or not all(isinstance(item, str) for item in raw_ids)
            ):
                raise ToolExecutionError("example_ids must be a non-empty list of strings")
            full_selection = raw_ids is None
            selection = getattr(self.evaluator, "selection", None)
            examples = getattr(selection, "examples", None)
            planned_units = len(raw_ids) if raw_ids is not None else (len(examples) if examples else 1)
            if int(state["evaluations"]) + planned_units > self.max_evals:
                raise ToolExecutionError(
                    f"evaluation needs {planned_units} units but only "
                    f"{self.max_evals - int(state['evaluations'])} remain"
                )
            if raw_ids is not None:
                subset_method = getattr(self.evaluator, "evaluate_examples", None)
                if subset_method is None:
                    raise ToolExecutionError("this evaluator does not support example_ids")
                score, info = subset_method(candidate, raw_ids)
            else:
                score, info = invoke_evaluator(self.evaluator, candidate)
            units = int(info.get("num_examples", 1))
            state["evaluations"] = int(state["evaluations"]) + units
            full_selection = bool(info.get("full_selection", full_selection))
            if full_selection:
                state["evaluated"][digest] = {
                    "candidate": candidate,
                    "score": score,
                    "info": info,
                }
                # Upstream EvalServer tracks the best score it observes; it
                # does not depend on the autonomous agent issuing a separate
                # file-management command. Mirror that deterministic argmax.
                if score > float(state["best_score"]):
                    state["best_candidate"] = candidate
                    state["best_score"] = score
                    atomic_write_text(self.workdir / "best_candidate.txt", candidate + "\n")
            append_jsonl(
                self.workdir / "evaluations.jsonl",
                {
                    "kind": "proposal" if full_selection else "diagnostic_subset",
                    "iteration": int(state["iterations"]) + 1,
                    "candidate_sha256": digest,
                    "candidate": candidate,
                    "score": score,
                    "info": info,
                    "evaluation_units": units,
                },
            )
            self._save_state(state)
            return {
                "candidate_sha256": digest,
                "score": score,
                "info": info,
                "cached": False,
                "full_selection": full_selection,
                "evaluation_units": units,
                "eligible_to_keep": full_selection,
            }

        def keep_candidate(arguments: dict[str, Any]) -> dict[str, Any]:
            candidate = candidate_from(arguments)
            digest = candidate_digest(candidate)
            evaluated = state["evaluated"].get(digest)
            if evaluated is None or evaluated.get("candidate") != candidate:
                raise ToolExecutionError("candidate must be evaluated before it can be kept")
            score = float(evaluated["score"])
            previous = float(state["best_score"])
            improved = score > previous
            already_best = candidate == state["best_candidate"] and score == previous
            if improved:
                state["best_candidate"] = candidate
                state["best_score"] = score
                atomic_write_text(self.workdir / "best_candidate.txt", candidate + "\n")
            self._save_state(state)
            return {
                "kept": improved or already_best,
                "already_best": already_best,
                "score": score,
                "previous_best_score": previous,
                "best_score": float(state["best_score"]),
                "rule": "strictly_greater",
            }

        tools = [
            tool_schema(
                "read_file",
                "Read a UTF-8 artifact inside this optimizer work directory.",
                {"path": {"type": "string"}},
                ["path"],
            ),
            tool_schema(
                "write_file",
                "Write candidate.txt or a note under scratch/.",
                {"path": {"type": "string"}, "content": {"type": "string"}},
                ["path", "content"],
            ),
            tool_schema(
                "evaluate_candidate",
                "Evaluate candidate text or a candidate artifact with the fixed task evaluator.",
                {
                    "candidate": {"type": "string"},
                    "path": {"type": "string", "default": "candidate.txt"},
                    "example_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional opaque example IDs for a diagnostic subset; full evaluation is required before keep_candidate.",
                    },
                },
            ),
            tool_schema(
                "keep_candidate",
                "Confirm the current best or promote an already evaluated strictly better candidate.",
                {
                    "candidate": {"type": "string"},
                    "path": {"type": "string", "default": "candidate.txt"},
                },
            ),
        ]
        handlers = {
            "read_file": read_file,
            "write_file": write_file,
            "evaluate_candidate": evaluate_candidate,
            "keep_candidate": keep_candidate,
        }

        stop_reason = "max_iterations"
        while int(state["iterations"]) < self.max_iterations:
            if int(state["evaluations"]) >= self.max_evals:
                stop_reason = "max_evals"
                break
            if self.no_progress_limit is not None and int(state["no_progress"]) >= self.no_progress_limit:
                stop_reason = "no_progress"
                break
            if ledger_exhausted(self.ledger):
                stop_reason = "budget_exhausted"
                break

            iteration = int(state["iterations"]) + 1
            before = float(state["best_score"])
            if iteration > 1 or self.resume:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Continue optimization iteration {iteration}. Current best score is "
                            f"{before:.12g}. Inspect the accumulated evidence, try a meaningful "
                            "prompt revision, and evaluate it. The harness retains the strict argmax."
                        ),
                    }
                )
            try:
                run_tool_agent(
                    client=self.client,
                    messages=messages,
                    ledger=self.ledger,
                    call_type="optimizer.autoresearch",
                    tools=tools,
                    handlers=handlers,
                    max_tokens=self.max_output_tokens,
                    max_turns=self.max_agent_turns,
                    metadata={"engine": self.name, "iteration": iteration},
                )
            except Exception as exc:
                if is_budget_exception(exc):
                    stop_reason = "budget_exhausted"
                    break
                raise

            state["iterations"] = iteration
            if float(state["best_score"]) > before:
                state["no_progress"] = 0
            else:
                state["no_progress"] = int(state["no_progress"]) + 1
            self._save(state, messages)

        state["stop_reason"] = stop_reason
        self._save(state, messages)
        best_candidate = ensure_candidate((self.workdir / "best_candidate.txt").read_text(encoding="utf-8"))
        return EngineResult(
            best_candidate=best_candidate,
            best_score=float(state["best_score"]),
            metadata={
                "engine": self.name,
                "workdir": str(self.workdir),
                "evaluations": int(state["evaluations"]),
                "iterations": int(state["iterations"]),
                "stop_reason": stop_reason,
                "persistent_conversation": True,
                "conversation_compactions": int(state.get("conversation_compactions", 0)),
            },
        )
