from __future__ import annotations

from decimal import Decimal
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from radiology_omni.budget import BudgetExceeded
from radiology_omni.checkpoint import CheckpointStore, atomic_write_json, read_json
from radiology_omni.config import ModelConfig, PipelineConfig
from radiology_omni.data import Example, Selection
from radiology_omni.engines import EngineResult
from radiology_omni.evaluator import (
    RadiologyCompositeEvaluator,
    RadiologyRougeEvaluator,
    make_report_client,
)
from radiology_omni.gepa_engine import BudgetedReflectionLM
from radiology_omni.metrics import ScoreComponents
from radiology_omni.openrouter import ChatResponse, OpenRouterClient, Usage
from radiology_omni.cli import build_parser
from radiology_omni.runner import (
    OmniRunner,
    SnapshottingStageLedger,
    _assert_stage_ledger_within_caps,
    choose_winner,
    plan_payload,
)


class FakeReportClient:
    def __init__(self) -> None:
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        record_id = kwargs["metadata"]["record_id"]
        return ChatResponse(
            content=f"generated {record_id}",
            tool_calls=(),
            usage=Usage(10, 10, 20, Decimal("0.00001")),
            model="deepseek/deepseek-v4-pro",
            provider="DeepSeek",
        )


class FakeGreen:
    def score(self, reference: str, hypothesis: str) -> float:
        assert reference and hypothesis
        return 0.6


def _selection() -> Selection:
    examples = tuple(
        Example(
            record_id=f"id-{index}",
            modality="CTH",
            radiologist="R1",
            keywords=f"finding {index}",
            report=f"reference {index}",
        )
        for index in range(2)
    )
    return Selection("CTH_R1", "CTH", "R1", examples)


def test_composite_evaluator_macro_average_and_pareto_shape(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "radiology_omni.evaluator.score_components",
        lambda **kwargs: ScoreComponents(green=0.6, rouge_l=0.8, composite=0.7),
    )
    evaluator = RadiologyCompositeEvaluator(
        selection=_selection(),
        openrouter_client=FakeReportClient(),
        ledger=object(),
        green_client=FakeGreen(),
        max_example_evals=2,
        log_path=tmp_path / "evaluations.jsonl",
    )
    score, info = evaluator.evaluate_candidate("safe report prompt")
    assert score == pytest.approx(0.7)
    assert info["mean_green"] == pytest.approx(0.6)
    assert info["mean_rouge_l_f1"] == pytest.approx(0.8)
    assert info["per_example_scores"] == {"example_0001": 0.7, "example_0002": 0.7}
    assert "selection" not in info
    assert all("record_id" not in row for row in info["worst_examples"])
    assert evaluator.optimization_dataset == ("example_0001", "example_0002")
    for messages, _kwargs in evaluator.openrouter_client.calls:
        user_prompt = messages[1]["content"]
        assert user_prompt.startswith("Keywords: finding ")
        assert "Modality:" not in user_prompt
        assert "Radiologist:" not in user_prompt
        assert "CTH" not in user_prompt
        assert "R1" not in user_prompt
        assert "id-" not in user_prompt
    assert evaluator.example_evals == 2
    assert len((tmp_path / "evaluations.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_evaluator_recovers_completed_report_rows_once_after_restart(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "radiology_omni.evaluator.score_components",
        lambda **kwargs: ScoreComponents(green=0.6, rouge_l=0.8, composite=0.7),
    )
    log_path = tmp_path / "evaluations.jsonl"
    first_client = FakeReportClient()
    first = RadiologyCompositeEvaluator(
        selection=_selection(),
        openrouter_client=first_client,
        ledger=object(),
        green_client=FakeGreen(),
        max_example_evals=2,
        log_path=log_path,
    )
    first.evaluate_candidate("safe report prompt")
    assert len(first_client.calls) == 2

    resumed_client = FakeReportClient()
    resumed = RadiologyCompositeEvaluator(
        selection=_selection(),
        openrouter_client=resumed_client,
        ledger=object(),
        green_client=FakeGreen(),
        max_example_evals=2,
        log_path=log_path,
    )
    score, info = resumed.evaluate_candidate("safe report prompt")

    assert score == pytest.approx(0.7)
    assert not resumed_client.calls
    assert info["num_examples"] == 2


def test_rouge_evaluator_uses_only_per_example_rouge_and_never_green(
    monkeypatch,
    tmp_path,
) -> None:
    values = {"generated id-0": 0.25, "generated id-1": 0.75}
    monkeypatch.setattr(
        "radiology_omni.evaluator.rouge_l_f1",
        lambda _reference, hypothesis: values[hypothesis],
    )
    client = FakeReportClient()
    evaluator = RadiologyRougeEvaluator(
        selection=_selection(),
        openrouter_client=client,
        ledger=object(),
        max_example_evals=2,
        log_path=tmp_path / "rouge_evaluations.jsonl",
    )

    score, info = evaluator.evaluate_candidate("safe report prompt")

    assert score == pytest.approx(0.5)
    assert info["formula"] == "mean_i(ROUGE_L_F1_i)"
    assert info["mean_rouge_l_f1"] == pytest.approx(0.5)
    assert info["per_example_scores"] == {"example_0001": 0.25, "example_0002": 0.75}
    assert "mean_green" not in info
    assert "mean_composite" not in info
    rows = [
        json.loads(line)
        for line in (tmp_path / "rouge_evaluations.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert {row["metric_mode"] for row in rows} == {"rouge_l_f1"}
    assert all(set(row["scores"]) == {"rouge_l_f1"} for row in rows)


def test_rouge_evaluator_rejects_empty_candidate_without_provider_call(tmp_path) -> None:
    client = FakeReportClient()
    log_path = tmp_path / "rouge_evaluations.jsonl"
    evaluator = RadiologyRougeEvaluator(
        selection=_selection(),
        openrouter_client=client,
        ledger=object(),
        max_example_evals=2,
        log_path=log_path,
    )

    score, info = evaluator.evaluate_candidate("   ")

    assert score == 0.0
    assert info["mean_rouge_l_f1"] == 0.0
    assert set(info["per_example_scores"].values()) == {0.0}
    assert {item["error"] for item in info["worst_examples"]} == {"empty_candidate"}
    assert not client.calls
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert {row["error"] for row in rows} == {"empty_candidate"}


def test_rouge_evaluator_recovers_only_rouge_rows_after_restart(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "radiology_omni.evaluator.rouge_l_f1",
        lambda _reference, _hypothesis: 0.4,
    )
    log_path = tmp_path / "rouge_evaluations.jsonl"
    first_client = FakeReportClient()
    first = RadiologyRougeEvaluator(
        selection=_selection(),
        openrouter_client=first_client,
        ledger=object(),
        max_example_evals=2,
        log_path=log_path,
    )
    first.evaluate_candidate("safe report prompt")
    assert len(first_client.calls) == 2

    resumed_client = FakeReportClient()
    resumed = RadiologyRougeEvaluator(
        selection=_selection(),
        openrouter_client=resumed_client,
        ledger=object(),
        max_example_evals=2,
        log_path=log_path,
    )
    score, info = resumed.evaluate_candidate("safe report prompt")

    assert score == pytest.approx(0.4)
    assert info["per_example_scores"] == {"example_0001": 0.4, "example_0002": 0.4}
    assert not resumed_client.calls


def test_winner_is_argmax_and_ties_follow_upstream_order() -> None:
    tied = {
        "gepa": EngineResult("g", 0.8),
        "autoresearch": EngineResult("a", 0.8),
        "meta_harness": EngineResult("m", 0.7),
    }
    assert choose_winner(tied)[0] == "gepa"
    tied["meta_harness"] = EngineResult("m", 0.9)
    assert choose_winner(tied)[0] == "meta_harness"


def test_final_program_exports_keywords_only_schema(tmp_path) -> None:
    runner = object.__new__(OmniRunner)
    runner.output_root = tmp_path
    result = EngineResult("keywords-only prompt", 0.8)
    phase1 = {engine: result for engine in ("gepa", "autoresearch", "meta_harness")}
    decision = {
        "scores": {engine: 0.7 for engine in phase1},
    }

    runner._export_final(_selection(), "gepa", result, phase1, decision)

    path = (
        tmp_path
        / "omni_4m_outputs"
        / "CTH_R1"
        / "optimized_omni_program_CTH_R1.json"
    )
    fields = json.loads(path.read_text(encoding="utf-8"))["generate"]["signature"]["fields"]
    assert [field["prefix"] for field in fields] == ["Keywords:", "Report:"]


def test_interrupted_reservation_is_conservatively_spent(tmp_path) -> None:
    snapshot = tmp_path / "ledger.json"
    first = SnapshottingStageLedger(
        snapshot_path=snapshot,
        token_limit=1_000,
        cost_limit_usd="1",
        jsonl_path=tmp_path / "usage.jsonl",
    )
    reservation = first.reserve(
        input_token_upper_bound=100,
        max_output_tokens=200,
        call_type="test",
    )
    second = SnapshottingStageLedger(
        snapshot_path=snapshot,
        token_limit=1_000,
        cost_limit_usd="1",
        jsonl_path=tmp_path / "usage.jsonl",
    )
    assert second.used_tokens == reservation.reserved_tokens
    assert second.reserved_tokens == 0
    assert second.remaining_tokens == 700


def test_report_client_only_disables_report_reasoning() -> None:
    original = OpenRouterClient(ModelConfig(reasoning_effort="high"), api_key="not-a-real-key")
    report = make_report_client(original)
    assert original.config.reasoning_effort == "high"
    assert report.config.reasoning_effort == "none"
    assert report.config.model == original.config.model
    assert report.config.temperature == 0.7
    assert report.config.top_p == 0.9


def test_gepa_reflection_budget_exhaustion_trips_upstream_cost_stopper() -> None:
    class ExhaustedClient:
        def complete(self, *args, **kwargs):
            raise BudgetExceeded("stage exhausted")

    ledger = SimpleNamespace(cost_limit_usd=Decimal("0.875"))
    lm = BudgetedReflectionLM(
        client=ExhaustedClient(),
        ledger=ledger,
        max_output_tokens=32_768,
        selection="CXR_R1",
    )

    with pytest.raises(BudgetExceeded, match="stage exhausted"):
        lm("reflect")

    assert lm.total_cost == pytest.approx(0.875)


def test_plan_is_exact_and_does_not_read_test_data() -> None:
    root = Path(__file__).resolve().parents[1]
    plan = plan_payload(
        workspace_root=root,
        dataset_root=root / "dataset_jsonl",
    )
    assert plan["tokens_per_engine_stage_per_selection"] == 125_000
    assert plan["minimum_stage_tokens"] == 106_250
    assert plan["completed_stage_token_range"] == [106_250, 125_000]
    assert plan["usd_per_engine_stage_per_selection"] == 0.109375
    assert plan["tokens_per_selection"] == 500_000
    assert plan["usd_per_selection"] == 0.4375
    assert plan["campaign_token_cap"] == 4_000_000
    assert plan["campaign_usd_cap"] == 3.5
    assert plan["maximum_tokens_for_requested_selections"] == 4_000_000
    assert plan["maximum_usd_for_requested_selections"] == 3.5
    assert plan["phase1_composition"] == "optimize_parallel"
    assert plan["phase1_optimization_metric"] == "mean_i(ROUGE_L_F1_i)"
    assert plan["green_required_during_phase1"] is False
    assert plan["test_data_read"] is False
    assert set(plan["selections"]) == {
        "CTH_R1", "CTH_R2", "CTH_R3", "CTH_R4",
        "CXR_R1", "CXR_R2", "CXR_R3", "CXR_R4",
    }


def test_single_selection_plan_has_its_proportional_campaign_allocation() -> None:
    root = Path(__file__).resolve().parents[1]
    plan = plan_payload(
        workspace_root=root,
        dataset_root=root / "dataset_jsonl",
        selections=("CTH_R1",),
    )

    assert plan["maximum_tokens_for_requested_selections"] == 500_000
    assert plan["maximum_usd_for_requested_selections"] == 0.4375


def test_forensic_audit_rejects_one_stage_over_its_own_cap() -> None:
    payload = {
        "token_limit": 1_000_000,
        "cost_limit_usd": "0.875",
        "used_tokens": 1_000_001,
        "used_cost_usd": "0.2",
        "reservations": [],
    }

    with pytest.raises(RuntimeError, match="exceeds its own cap"):
        _assert_stage_ledger_within_caps(payload, label="phase1/gepa/CTH_R1")


def test_forensic_audit_rejects_one_stage_below_required_utilization() -> None:
    payload = {
        "token_limit": 1_000_000,
        "cost_limit_usd": "0.875",
        "used_tokens": 849_999,
        "used_cost_usd": "0.4",
        "reservations": [],
    }

    with pytest.raises(RuntimeError, match="below minimum token utilization"):
        _assert_stage_ledger_within_caps(
            payload,
            label="phase1/gepa/CTH_R1",
            minimum_tokens=850_000,
        )


def _write_audit_stage(
    runner: OmniRunner,
    *,
    phase: str,
    engine: str,
    used_tokens: int,
) -> None:
    stage_dir = runner.output_root / "stages" / phase / engine / "CTH_R1"
    atomic_write_json(
        stage_dir / "ledger.json",
        {
            "token_limit": runner.config.budget.per_engine_stage_tokens,
            "cost_limit_usd": str(runner.config.budget.per_engine_stage_usd),
            "used_tokens": used_tokens,
            "used_cost_usd": "0.04",
            "reservations": [],
        },
    )
    runner.store.mark_complete(f"{phase}/{engine}/CTH_R1")


def _audit_runner(tmp_path: Path) -> OmniRunner:
    runner = object.__new__(OmniRunner)
    runner.output_root = tmp_path
    runner.config = PipelineConfig()
    runner.store = CheckpointStore(tmp_path / "checkpoints")
    return runner


def test_phase1_audit_checks_each_stage_minimum_not_only_the_sum(tmp_path) -> None:
    runner = _audit_runner(tmp_path)
    _write_audit_stage(runner, phase="phase1", engine="gepa", used_tokens=106_249)
    _write_audit_stage(runner, phase="phase1", engine="autoresearch", used_tokens=125_000)
    _write_audit_stage(runner, phase="phase1", engine="meta_harness", used_tokens=125_000)

    with pytest.raises(RuntimeError, match="below minimum token utilization"):
        runner._audit_phase1(("CTH_R1",))


def test_full_audit_checks_phase2_stage_minimum(tmp_path) -> None:
    runner = _audit_runner(tmp_path)
    for engine in ("gepa", "autoresearch", "meta_harness"):
        _write_audit_stage(runner, phase="phase1", engine=engine, used_tokens=110_000)
    atomic_write_json(
        tmp_path / "composite_decisions" / "CTH_R1.json",
        {"winner": "gepa"},
    )
    _write_audit_stage(runner, phase="phase2", engine="gepa", used_tokens=106_249)

    with pytest.raises(RuntimeError, match="below minimum token utilization"):
        runner._audit(("CTH_R1",))


class _FakeStageLedger:
    def __init__(self, used_tokens: int) -> None:
        self.used_tokens = used_tokens
        self.used_cost_usd = Decimal("0.04")

    def snapshot(self) -> dict[str, object]:
        return {
            "token_limit": 125_000,
            "cost_limit_usd": "0.109375",
            "used_tokens": self.used_tokens,
            "used_cost_usd": str(self.used_cost_usd),
            "reservations": [],
        }


def test_underfilled_stage_is_not_completed_and_rerun_resumes_state(
    monkeypatch, tmp_path
) -> None:
    runner = object.__new__(OmniRunner)
    runner.workspace_root = tmp_path
    runner.output_root = tmp_path / "output"
    runner.output_root.mkdir()
    runner.config = PipelineConfig()
    runner.store = CheckpointStore(runner.output_root / "checkpoints")
    runner.resume = True
    runner.client = object()
    runner.report_client = object()
    runner.green_client = object()
    ledgers = iter((_FakeStageLedger(106_249), _FakeStageLedger(110_000)))
    monkeypatch.setattr(runner, "_ledger", lambda *_args: next(ledgers))

    optimizer_calls: list[dict[str, object]] = []

    class FakeOptimizer:
        def __init__(self, **kwargs) -> None:
            optimizer_calls.append(kwargs)
            workdir = Path(kwargs["workdir"])
            workdir.mkdir(parents=True, exist_ok=True)
            (workdir / "state.json").write_text("{}", encoding="utf-8")

        def run(self, *_args, **_kwargs) -> EngineResult:
            return EngineResult("candidate", 0.75)

    monkeypatch.setattr("radiology_omni.runner.MetaHarnessEngine", FakeOptimizer)
    stage_key = "phase1/meta_harness/CTH_R1"

    with pytest.raises(RuntimeError, match="below minimum token utilization"):
        runner._run_stage(
            phase="phase1",
            engine="meta_harness",
            selection=_selection(),
            seed_candidate="seed",
        )

    assert not runner.store.is_complete(stage_key)
    assert not (
        runner.output_root / "stages/phase1/meta_harness/CTH_R1/result.json"
    ).exists()
    failed_audit = read_json(
        runner.output_root / "stages/phase1/meta_harness/CTH_R1/stage_audit.json"
    )
    assert failed_audit["used_or_conservatively_reserved_tokens"] == 106_249
    assert failed_audit["within_required_token_band"] is False

    resumed = runner._run_stage(
        phase="phase1",
        engine="meta_harness",
        selection=_selection(),
        seed_candidate="seed",
    )

    assert resumed.best_candidate == "candidate"
    assert optimizer_calls[0]["resume"] is False
    assert optimizer_calls[1]["resume"] is True
    assert optimizer_calls[1]["max_iterations"] == 1_000_000
    assert runner.store.is_complete(stage_key)
    passed_audit = read_json(
        runner.output_root / "stages/phase1/meta_harness/CTH_R1/stage_audit.json"
    )
    assert passed_audit["used_or_conservatively_reserved_tokens"] == 110_000
    assert passed_audit["within_required_token_band"] is True


def test_phase1_exports_all_candidates_without_premature_winner(tmp_path) -> None:
    runner = object.__new__(OmniRunner)
    runner.output_root = tmp_path
    results = {
        "gepa": EngineResult("gepa prompt", 0.61),
        "autoresearch": EngineResult("winning prompt", 0.82),
        "meta_harness": EngineResult("meta prompt", 0.73),
    }

    registry = runner._write_phase1_candidates(_selection(), results)

    assert registry["selection_status"] == "pending_matched_composite_rerank"
    assert registry["optimization_metric"] == "mean_rouge_l_f1"
    assert set(registry["candidates"]) == {"gepa", "autoresearch", "meta_harness"}
    for engine, result in results.items():
        prompt_path = tmp_path / registry["candidates"][engine]["prompt_path"]
        assert prompt_path.read_text(encoding="utf-8") == result.best_candidate + "\n"
    assert not (tmp_path / "composite_decisions" / "CTH_R1.json").exists()
    assert not (tmp_path / "phase1_winners").exists()


def test_phase2_requires_verified_composite_rerank_decision(monkeypatch, tmp_path) -> None:
    runner = object.__new__(OmniRunner)
    runner.output_root = tmp_path
    results = {
        "gepa": EngineResult("gepa prompt", 0.61),
        "autoresearch": EngineResult("winning prompt", 0.82),
        "meta_harness": EngineResult("meta prompt", 0.73),
    }
    runner._write_phase1_candidates(_selection(), results)
    monkeypatch.setattr(
        runner,
        "_read_completed_stage",
        lambda _phase, engine, _selection_name, **_kwargs: results[engine],
    )
    digests = {
        engine: hashlib.sha256(result.best_candidate.encode("utf-8")).hexdigest()
        for engine, result in results.items()
    }
    decision_path = tmp_path / "composite_decisions" / "CTH_R1.json"
    atomic_write_json(
        decision_path,
        {
            "schema_version": 1,
            "status": "complete",
            "selection": "CTH_R1",
            "metric_name": "mean_green_rouge_l_f1",
            "equation": "argmax_engine(mean_i((GREEN_i + ROUGE_L_F1_i) / 2))",
            "candidate_sha256s": digests,
            "scores": {
                "gepa": {"mean_composite": 0.7},
                "autoresearch": {"mean_composite": 0.9},
                "meta_harness": {"mean_composite": 0.8},
            },
            "winner": "autoresearch",
            "winner_candidate_sha256": digests["autoresearch"],
        },
    )

    loaded, winner, result, _decision = runner._require_phase1(_selection())
    assert loaded == results
    assert winner == "autoresearch"
    assert result.best_candidate == "winning prompt"

    tampered = json.loads(decision_path.read_text(encoding="utf-8"))
    tampered["winner"] = "gepa"
    decision_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="winner mismatch"):
        runner._require_phase1(_selection())


def test_full_run_refuses_to_skip_composite_rerank_boundary() -> None:
    with pytest.raises(RuntimeError, match="cannot run in one command"):
        OmniRunner.run(SimpleNamespace(), selections=("CTH_R1",))


def test_cli_exposes_split_paid_commands_with_serial_low_ram_option() -> None:
    parser = build_parser()
    phase1 = parser.parse_args(
        [
            "phase1",
            "--output-root",
            "out",
            "--serial-phase1",
            "--confirm-paid-run",
        ]
    )
    phase2 = parser.parse_args(
        ["phase2", "--output-root", "out", "--confirm-paid-run"]
    )

    assert phase1.command == "phase1"
    assert phase1.serial_phase1 is True
    assert not hasattr(phase1, "green_url")
    assert phase2.command == "phase2"
    assert not hasattr(phase2, "no_resume")


def test_runner_construction_has_no_phase1_green_dependency(tmp_path) -> None:
    runner = OmniRunner(
        workspace_root=tmp_path,
        dataset_root=tmp_path / "dataset_jsonl",
        output_root=tmp_path / "outputs",
        api_key="not-a-real-key",
        phase1_parallel=False,
    )

    assert not hasattr(runner, "green_client")
    assert not hasattr(runner, "green_url")
