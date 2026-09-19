"""Small, safe primitives for OpenRouter-backed optimization agents.

The engines in this package deliberately expose artifact tools instead of a
shell.  An optimizer may inspect its own work directory, write prompt
candidates, and ask the Python evaluator to score them; it cannot execute
commands or access files outside that directory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, MutableSequence, Protocol, Sequence


JSON = dict[str, Any]
Message = dict[str, Any]


class CandidateEvaluator(Protocol):
    """Minimal evaluator contract shared by all optimizer engines."""

    def evaluate_candidate(self, candidate: str) -> tuple[float, dict[str, Any]]:
        """Return an aggregate score and evaluator side information."""


class OpenRouterClientProtocol(Protocol):
    """Structural subset of :class:`radiology_omni.openrouter.OpenRouterClient`."""

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        ledger: Any,
        call_type: str,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Any:
        """Create one budget-accounted chat completion."""


@dataclass(frozen=True)
class EngineResult:
    """Provider-independent result returned by an optimization engine."""

    best_candidate: str
    best_score: float
    metadata: Mapping[str, Any] = field(default_factory=dict)


class ToolExecutionError(RuntimeError):
    """A recoverable error returned to the agent as a tool result."""


def candidate_digest(candidate: str) -> str:
    return hashlib.sha256(candidate.encode("utf-8")).hexdigest()


def ensure_candidate(candidate: Any) -> str:
    if not isinstance(candidate, str):
        raise ToolExecutionError("candidate must be a string")
    candidate = candidate.strip()
    if not candidate:
        raise ToolExecutionError("candidate must not be empty")
    if len(candidate) > 250_000:
        raise ToolExecutionError("candidate exceeds the 250,000 character safety limit")
    return candidate


def invoke_evaluator(
    evaluator: CandidateEvaluator | Callable[[str], tuple[float, Mapping[str, Any]]],
    candidate: str,
) -> tuple[float, dict[str, Any]]:
    """Call either the protocol method or a plain evaluator function."""

    if hasattr(evaluator, "evaluate_candidate"):
        value = evaluator.evaluate_candidate(candidate)  # type: ignore[union-attr]
    elif callable(evaluator):
        value = evaluator(candidate)
    else:  # pragma: no cover - defensive guard for untyped callers
        raise TypeError("evaluator must be callable or implement evaluate_candidate")
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("evaluator must return (score, info)")
    score, info = value
    score = float(score)
    if not math.isfinite(score):
        raise ValueError(f"evaluator returned a non-finite score: {score!r}")
    if not isinstance(info, Mapping):
        raise TypeError("evaluator info must be a mapping")
    return score, dict(info)


def visible_training_examples(evaluator: CandidateEvaluator) -> tuple[tuple[str, JSON], ...]:
    """Return optimizer-visible examples without source or routing metadata."""

    selection = getattr(evaluator, "selection", None)
    examples = getattr(selection, "examples", None)
    if not examples:
        return ()
    return tuple(
        (
            f"example_{index:04d}",
            {
                "example_id": f"example_{index:04d}",
                "keywords": example.keywords,
                "report": example.report,
            },
        )
        for index, example in enumerate(examples, start=1)
    )


def resolve_work_path(workdir: Path, relative_path: str) -> Path:
    """Resolve a relative artifact path and reject directory traversal."""

    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ToolExecutionError("path must be a non-empty relative path")
    raw = Path(relative_path)
    if raw.is_absolute():
        raise ToolExecutionError("absolute paths are not allowed")
    root = workdir.resolve()
    target = (root / raw).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ToolExecutionError("path escapes the engine work directory") from exc
    return target


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
    )


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    """Append one durable JSON record.

    An append is intentionally used for traces: a truncated final line after a
    machine failure can be discarded without losing earlier evaluations.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def tool_schema(name: str, description: str, properties: JSON, required: Sequence[str] = ()) -> JSON:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }


def _tool_call_parts(tool_call: Any) -> tuple[str, str, JSON]:
    if isinstance(tool_call, Mapping):
        call_id = str(tool_call.get("id", ""))
        function = tool_call.get("function")
        if isinstance(function, Mapping):
            name = str(function.get("name", ""))
            arguments = function.get("arguments", {})
        else:
            name = str(tool_call.get("name", ""))
            arguments = tool_call.get("arguments", {})
    else:
        call_id = str(getattr(tool_call, "id", ""))
        name = str(getattr(tool_call, "name", ""))
        arguments = getattr(tool_call, "arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ToolExecutionError(f"tool arguments are not valid JSON: {exc}") from exc
    if not isinstance(arguments, Mapping):
        raise ToolExecutionError("tool arguments must be a JSON object")
    return call_id or f"call_{hashlib.sha1(repr(tool_call).encode()).hexdigest()[:12]}", name, dict(arguments)


def _assistant_message(response: Any) -> Message:
    content = getattr(response, "content", "")
    calls = tuple(getattr(response, "tool_calls", ()) or ())
    message: Message = {"role": "assistant", "content": content or ""}
    raw = getattr(response, "raw", None)
    if isinstance(raw, Mapping):
        choices = raw.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            raw_message = choices[0].get("message")
            if isinstance(raw_message, Mapping):
                # OpenRouter requires these opaque reasoning blocks to be sent
                # back unchanged across tool turns.
                for key in ("reasoning", "reasoning_details"):
                    if key in raw_message:
                        message[key] = raw_message[key]
    if calls:
        serialized: list[JSON] = []
        for call in calls:
            call_id, name, arguments = _tool_call_parts(call)
            serialized.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            )
        message["tool_calls"] = serialized
    return message


def remaining_tokens(ledger: Any) -> int | None:
    value = getattr(ledger, "remaining_tokens", None)
    if callable(value):
        value = value()
    if value is None:
        return None
    return max(0, int(value))


def remaining_usd(ledger: Any) -> float | None:
    value = getattr(ledger, "remaining_usd", None)
    if callable(value):
        value = value()
    if value is None:
        return None
    return max(0.0, float(value))


def ledger_exhausted(ledger: Any) -> bool:
    explicit = getattr(ledger, "exhausted", None)
    if callable(explicit):
        explicit = explicit()
    if explicit is not None and bool(explicit):
        return True
    tokens = remaining_tokens(ledger)
    dollars = remaining_usd(ledger)
    return (tokens is not None and tokens <= 0) or (dollars is not None and dollars <= 0.0)


def completion_limit(ledger: Any, requested: int) -> int:
    if requested <= 0:
        raise ValueError("requested completion limit must be positive")
    tokens = remaining_tokens(ledger)
    return requested if tokens is None else min(requested, tokens)


def is_budget_exception(error: BaseException) -> bool:
    """Recognize budget failures without coupling engines to one ledger class."""

    return error.__class__.__name__ in {
        "BudgetExceeded",
        "BudgetExhausted",
        "BudgetExceededError",
        "InsufficientBudgetError",
    }


ToolHandler = Callable[[JSON], Any]


@dataclass(frozen=True)
class AgentTurnResult:
    turns: int
    tool_calls: int
    ended_without_tools: bool


def run_tool_agent(
    *,
    client: OpenRouterClientProtocol,
    messages: MutableSequence[Message],
    ledger: Any,
    call_type: str,
    tools: Sequence[Mapping[str, Any]],
    handlers: Mapping[str, ToolHandler],
    max_tokens: int,
    max_turns: int,
    metadata: Mapping[str, Any] | None = None,
) -> AgentTurnResult:
    """Run a bounded OpenAI-style tool loop against explicit safe handlers."""

    if max_turns <= 0:
        raise ValueError("max_turns must be positive")
    tool_count = 0
    for turn in range(1, max_turns + 1):
        limit = completion_limit(ledger, max_tokens)
        if limit <= 0 or ledger_exhausted(ledger):
            return AgentTurnResult(turn - 1, tool_count, False)
        response = client.complete(
            list(messages),
            max_tokens=limit,
            ledger=ledger,
            call_type=call_type,
            tools=tools,
            tool_choice="auto",
            metadata=dict(metadata or {}),
        )
        assistant = _assistant_message(response)
        messages.append(assistant)
        calls = tuple(getattr(response, "tool_calls", ()) or ())
        if not calls:
            return AgentTurnResult(turn, tool_count, True)
        for call in calls:
            try:
                call_id, name, arguments = _tool_call_parts(call)
                handler = handlers.get(name)
                if handler is None:
                    raise ToolExecutionError(f"unknown tool: {name!r}")
                output = handler(arguments)
                payload = {"ok": True, "result": output}
            except (ToolExecutionError, KeyError) as exc:
                # Invalid agent actions are recoverable and visible to the next
                # model turn. Evaluator/provider failures intentionally propagate.
                call_id = str(getattr(call, "id", "")) or "invalid_tool_call"
                name = str(getattr(call, "name", ""))
                payload = {"ok": False, "error": str(exc)}
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": json.dumps(payload, ensure_ascii=False, default=str),
                }
            )
            tool_count += 1
    return AgentTurnResult(max_turns, tool_count, False)


def extract_per_example_scores(info: Mapping[str, Any]) -> dict[str, float]:
    """Normalize common evaluator side-information shapes for Pareto tracking."""

    for key in ("per_example_scores", "example_scores"):
        value = info.get(key)
        if isinstance(value, Mapping):
            normalized: dict[str, float] = {}
            for example_id, score in value.items():
                numeric = float(score)
                if math.isfinite(numeric):
                    normalized[str(example_id)] = numeric
            return normalized

    examples = info.get("examples")
    if isinstance(examples, Sequence) and not isinstance(examples, (str, bytes)):
        normalized = {}
        for row in examples:
            if not isinstance(row, Mapping):
                continue
            example_id = row.get("example_id", row.get("record_id", row.get("id")))
            score = row.get("composite", row.get("score"))
            if example_id is None or score is None:
                continue
            numeric = float(score)
            if math.isfinite(numeric):
                normalized[str(example_id)] = numeric
        return normalized
    return {}
