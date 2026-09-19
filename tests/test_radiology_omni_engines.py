from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from types import SimpleNamespace

import pytest

from radiology_omni.engines import AutoResearchEngine, MetaHarnessEngine
from radiology_omni.engines.openrouter_agent import (
    ToolExecutionError,
    resolve_work_path,
    visible_training_examples,
)


@dataclass(frozen=True)
class FakeToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class FakeResponse:
    content: str = ""
    tool_calls: tuple[FakeToolCall, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)


class FakeLedger:
    remaining_tokens = 1_000_000
    remaining_usd = 1.0


class ScriptedClient:
    def __init__(self, script: list[FakeResponse]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        if not self.script:
            raise AssertionError("unexpected OpenRouter completion")
        return self.script.pop(0)


class MappingEvaluator:
    def __init__(self, values: dict[str, tuple[float, dict[str, Any]]]) -> None:
        self.values = values
        self.calls: list[str] = []

    def evaluate_candidate(self, candidate: str) -> tuple[float, dict[str, Any]]:
        self.calls.append(candidate)
        return self.values[candidate]


def tool(call_id: str, name: str, **arguments: Any) -> FakeToolCall:
    return FakeToolCall(call_id, name, arguments)


def test_work_paths_are_confined(tmp_path: Path) -> None:
    assert resolve_work_path(tmp_path, "scratch/note.md").is_relative_to(tmp_path)
    with pytest.raises(ToolExecutionError):
        resolve_work_path(tmp_path, "../secret.txt")
    with pytest.raises(ToolExecutionError):
        resolve_work_path(tmp_path, str((tmp_path.parent / "secret.txt").resolve()))


def test_visible_training_examples_strip_routing_metadata() -> None:
    source = SimpleNamespace(
        record_id="cth_train_r1_000001",
        modality="CTH",
        radiologist="R1",
        keywords="no acute hemorrhage",
        report="No acute intracranial hemorrhage.",
    )
    evaluator = SimpleNamespace(selection=SimpleNamespace(examples=(source,)))

    rows = visible_training_examples(evaluator)

    assert rows == (
        (
            "example_0001",
            {
                "example_id": "example_0001",
                "keywords": source.keywords,
                "report": source.report,
            },
        ),
    )
    assert not ({"record_id", "modality", "radiologist"} & rows[0][1].keys())


def test_tool_loop_replays_openrouter_reasoning_details_unchanged(tmp_path: Path) -> None:
    reasoning_details = [{"type": "reasoning.text", "text": "inspect evidence", "id": "r1"}]
    client = ScriptedClient(
        [
            FakeResponse(
                tool_calls=(tool("r1", "read_file", path="note.txt"),),
                raw={
                    "choices": [
                        {"message": {"reasoning": "inspect", "reasoning_details": reasoning_details}}
                    ]
                },
            ),
            FakeResponse(content="done"),
        ]
    )
    from radiology_omni.engines.openrouter_agent import run_tool_agent, tool_schema

    messages = [{"role": "user", "content": "work"}]
    run_tool_agent(
        client=client,
        messages=messages,
        ledger=FakeLedger(),
        call_type="test.reasoning",
        tools=[tool_schema("read_file", "read", {"path": {"type": "string"}}, ["path"])],
        handlers={"read_file": lambda args: {"content": args["path"]}},
        max_tokens=100,
        max_turns=2,
    )

    replayed = client.calls[1]["messages"]
    assistant = next(message for message in replayed if message["role"] == "assistant")
    assert assistant["reasoning"] == "inspect"
    assert assistant["reasoning_details"] == reasoning_details


def test_autoresearch_uses_persistent_conversation_and_strict_keep(tmp_path: Path) -> None:
    seed = "seed prompt"
    first = "better prompt"
    second = "best prompt"
    evaluator = MappingEvaluator(
        {
            seed: (0.2, {"per_example_scores": {"r1": 0.2}}),
            first: (0.6, {"per_example_scores": {"r1": 0.6}}),
            second: (0.8, {"per_example_scores": {"r1": 0.8}}),
        }
    )
    client = ScriptedClient(
        [
            FakeResponse(
                tool_calls=(
                    tool("a1", "evaluate_candidate", candidate=first),
                    tool("a2", "keep_candidate", candidate=first),
                )
            ),
            FakeResponse("iteration one done"),
            FakeResponse(
                tool_calls=(
                    tool("a3", "evaluate_candidate", candidate=second),
                    tool("a4", "keep_candidate", candidate=second),
                )
            ),
            FakeResponse("iteration two done"),
        ]
    )
    engine = AutoResearchEngine(
        client=client,
        evaluator=evaluator,
        ledger=FakeLedger(),
        workdir=tmp_path / "autoresearch",
        max_evals=3,
        max_iterations=2,
        no_progress_limit=2,
    )

    result = engine.run(seed, objective="Maximize mean GREEN/ROUGE composite score.")

    assert result.best_candidate == second
    assert result.best_score == pytest.approx(0.8)
    assert evaluator.calls == [seed, first, second]
    assert (tmp_path / "autoresearch" / "best_candidate.txt").read_text().strip() == second
    assert result.metadata["persistent_conversation"] is True
    # The first request in iteration two contains the complete iteration-one
    # exchange, demonstrating a persistent AutoResearch session.
    iteration_two_first = next(
        call for call in client.calls if call["metadata"]["iteration"] == 2
    )
    assert len(iteration_two_first["messages"]) > 2
    assert any(message.get("role") == "tool" for message in iteration_two_first["messages"])
    assert all(call["call_type"] == "optimizer.autoresearch" for call in client.calls)


def test_autoresearch_does_not_keep_ties(tmp_path: Path) -> None:
    evaluator = MappingEvaluator({"seed": (0.5, {}), "tie": (0.5, {})})
    client = ScriptedClient(
        [
            FakeResponse(
                tool_calls=(
                    tool("t1", "evaluate_candidate", candidate="tie"),
                    tool("t2", "keep_candidate", candidate="tie"),
                )
            ),
            FakeResponse("done"),
        ]
    )
    result = AutoResearchEngine(
        client=client,
        evaluator=evaluator,
        ledger=FakeLedger(),
        workdir=tmp_path / "tie",
        max_evals=2,
        max_iterations=1,
    ).run("seed", objective="Improve")
    assert result.best_candidate == "seed"
    assert result.best_score == pytest.approx(0.5)


def test_autoresearch_tracks_best_full_evaluation_without_keep_tool(tmp_path: Path) -> None:
    evaluator = MappingEvaluator({"seed": (0.2, {}), "better": (0.9, {})})
    client = ScriptedClient(
        [
            FakeResponse(tool_calls=(tool("e1", "evaluate_candidate", candidate="better"),)),
            FakeResponse("done"),
        ]
    )
    result = AutoResearchEngine(
        client=client,
        evaluator=evaluator,
        ledger=FakeLedger(),
        workdir=tmp_path / "automatic-best",
        max_evals=2,
        max_iterations=1,
    ).run("seed", objective="Improve")

    assert result.best_candidate == "better"
    assert result.best_score == pytest.approx(0.9)


def test_autoresearch_compacts_exhausted_conversation_when_budget_remains(tmp_path: Path) -> None:
    workdir = tmp_path / "resume-compaction"
    workdir.mkdir()
    seed = "seed prompt"
    (workdir / "program.md").write_text("objective", encoding="utf-8")
    (workdir / "candidate.txt").write_text(seed, encoding="utf-8")
    (workdir / "best_candidate.txt").write_text(seed, encoding="utf-8")
    (workdir / "evaluations.jsonl").write_text("", encoding="utf-8")
    (workdir / "state.json").write_text(
        json.dumps(
            {
                "version": 1,
                "seed_candidate_sha256": hashlib.sha256(seed.encode()).hexdigest(),
                "best_candidate": seed,
                "best_score": 0.5,
                "evaluations": 1,
                "iterations": 1,
                "no_progress": 0,
                "evaluated": {},
                "stop_reason": "budget_exhausted",
            }
        ),
        encoding="utf-8",
    )
    (workdir / "messages.json").write_text(
        json.dumps([{"role": "user", "content": "old conversation marker" * 10_000}]),
        encoding="utf-8",
    )
    client = ScriptedClient([FakeResponse("done")])

    result = AutoResearchEngine(
        client=client,
        evaluator=MappingEvaluator({seed: (0.5, {})}),
        ledger=FakeLedger(),
        workdir=workdir,
        max_evals=10,
        max_iterations=2,
        resume=True,
    ).run(seed, objective="Improve")

    sent = client.calls[0]["messages"]
    assert len(sent) == 3  # compact system/user plus the iteration continuation
    assert all("old conversation marker" not in str(message) for message in sent)
    assert result.metadata["conversation_compactions"] == 1
    events = [json.loads(line) for line in (workdir / "evaluations.jsonl").read_text().splitlines()]
    assert events[0]["kind"] == "conversation_compaction"


def test_meta_harness_fresh_sessions_and_strict_frontiers(tmp_path: Path) -> None:
    seed = "seed"
    aggregate_winner = "aggregate winner"
    tied_overall = "tied overall"
    example_specialist = "example specialist"
    evaluator = MappingEvaluator(
        {
            seed: (0.2, {"per_example_scores": {"r1": 0.2, "r2": 0.2}}),
            aggregate_winner: (
                0.6,
                {"per_example_scores": {"r1": 0.7, "r2": 0.5}},
            ),
            tied_overall: (
                0.6,
                {"per_example_scores": {"r1": 0.6, "r2": 0.8}},
            ),
            example_specialist: (
                0.4,
                {"per_example_scores": {"r1": 0.9, "r2": 0.3}},
            ),
        }
    )
    client = ScriptedClient(
        [
            FakeResponse(
                tool_calls=(
                    tool("m1", "write_candidate", candidate=aggregate_winner, label="overall"),
                    tool("m2", "write_candidate", candidate=tied_overall, label="r2"),
                )
            ),
            FakeResponse("first proposal batch complete"),
            FakeResponse(
                tool_calls=(
                    tool("m3", "write_candidate", candidate=example_specialist, label="r1"),
                )
            ),
            FakeResponse("second proposal batch complete"),
        ]
    )
    workdir = tmp_path / "meta"
    result = MetaHarnessEngine(
        client=client,
        evaluator=evaluator,
        ledger=FakeLedger(),
        workdir=workdir,
        max_evals=4,
        max_iterations=2,
        no_progress_limit=2,
    ).run(seed, objective="Maximize mean GREEN/ROUGE composite score.")

    assert result.best_candidate == aggregate_winner
    assert result.best_score == pytest.approx(0.6)
    assert result.metadata["fresh_conversation_per_iteration"] is True
    assert evaluator.calls == [seed, aggregate_winner, tied_overall, example_specialist]

    frontier = json.loads((workdir / "state" / "frontier.json").read_text())
    # Equal aggregate scores never replace the overall winner.
    assert frontier["best_candidate"] == aggregate_winner
    # Strict per-example improvements can come from candidates that do not win
    # the aggregate frontier.
    assert frontier["per_example"]["r1"]["candidate"] == example_specialist
    assert frontier["per_example"]["r2"]["candidate"] == tied_overall
    for pending in (workdir / "state").glob("pending_eval_iter*.json"):
        rows = json.loads(pending.read_text())["candidates"]
        assert all(row["status"] == "complete" for row in rows)

    first_calls: dict[int, dict[str, Any]] = {}
    for call in client.calls:
        first_calls.setdefault(call["metadata"]["iteration"], call)
    assert set(first_calls) == {1, 2}
    assert len(first_calls[1]["messages"]) == 2
    assert len(first_calls[2]["messages"]) == 2
    assert all(call["call_type"] == "optimizer.meta_harness" for call in client.calls)


def test_meta_harness_enforces_three_candidate_limit(tmp_path: Path) -> None:
    evaluator = MappingEvaluator(
        {
            "seed": (0.0, {}),
            "one": (0.1, {}),
            "two": (0.2, {}),
            "three": (0.3, {}),
        }
    )
    client = ScriptedClient(
        [
            FakeResponse(
                tool_calls=tuple(
                    tool(f"c{i}", "write_candidate", candidate=value)
                    for i, value in enumerate(("one", "two", "three", "four"), 1)
                )
            ),
            FakeResponse("done"),
        ]
    )
    workdir = tmp_path / "limit"
    result = MetaHarnessEngine(
        client=client,
        evaluator=evaluator,
        ledger=FakeLedger(),
        workdir=workdir,
        max_evals=4,
        max_iterations=1,
    ).run("seed", objective="Improve")
    assert result.best_candidate == "three"
    pending = json.loads((workdir / "state" / "pending_eval_iter0001.json").read_text())
    assert len(pending["candidates"]) == 3
    assert "four" not in evaluator.calls


def test_engine_modules_do_not_require_official_gepa() -> None:
    # Importing these adapters must remain possible in isolated tests before an
    # upstream GEPA checkout is installed or registered.
    assert AutoResearchEngine.name == "autoresearch_openrouter"
    assert MetaHarnessEngine.name == "meta_harness_openrouter"
