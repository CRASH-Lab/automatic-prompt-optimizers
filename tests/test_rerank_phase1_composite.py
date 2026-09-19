from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import zipfile

import pytest

from radiology_omni.config import ModelConfig, PipelineConfig
from radiology_omni.data import Example, Selection
from radiology_omni.openrouter import (
    ChatResponse,
    OpenRouterClient,
    OpenRouterResponseError,
    Usage,
)
from scripts.rerank_phase1_composite import (
    DurableUsageLedger,
    ENGINE_ORDER,
    EQUATION,
    RerankError,
    _write_global_outputs,
    build_plan,
    evaluate_candidate,
    preflight_with_registered_price_ceiling,
    write_decision,
)


def _selection(size: int = 2) -> Selection:
    return Selection(
        name="CTH_R1",
        modality="CTH",
        radiologist="R1",
        examples=tuple(
            Example(
                record_id=f"cth_train_r1_{index:06d}",
                modality="CTH",
                radiologist="R1",
                keywords=f"finding {index}",
                report=f"Reference report {index}.",
            )
            for index in range(1, size + 1)
        ),
    )


class FakeReportClient:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, _messages, **kwargs) -> ChatResponse:
        self.calls += 1
        response = ChatResponse(
            content=f"Generated report {self.calls}.",
            tool_calls=(),
            usage=Usage(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                cost=Decimal("0.001"),
            ),
            model="deepseek/deepseek-v4-pro",
            provider="GMICloud",
            response_id=f"response-{self.calls}",
            raw={"choices": [{"finish_reason": "stop"}]},
        )
        ledger = kwargs["ledger"]
        reservation = ledger.reserve(
            input_token_upper_bound=10,
            max_output_tokens=kwargs["max_tokens"],
            call_type=kwargs["call_type"],
            metadata=kwargs.get("metadata"),
        )
        ledger.commit(
            reservation,
            response.usage,
            model=response.model,
            provider=response.provider,
            response_id=response.response_id,
        )
        return response


class FakeGreen:
    def __init__(self, *, fail_first: bool = False) -> None:
        self.fail_first = fail_first
        self.calls = 0

    def score(self, _reference: str, _hypothesis: str) -> float:
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise RuntimeError("synthetic GREEN failure")
        return 0.8


def _endpoint_payload(*, prompt: str, completion: str) -> dict:
    return {
        "data": {
            "id": "deepseek/deepseek-v4-pro",
            "endpoints": [
                {
                    "provider_name": "GMICloud",
                    "status": 0,
                    "context_length": 1_048_576,
                    "max_completion_tokens": None,
                    "supported_parameters": [
                        "max_tokens",
                        "temperature",
                        "top_p",
                        "tools",
                        "tool_choice",
                        "reasoning_effort",
                    ],
                    "pricing": {"prompt": prompt, "completion": completion},
                }
            ],
        }
    }


def test_rerank_plan_uses_upstream_vote_outside_budget_semantics() -> None:
    candidates = {
        "CTH_R1": {engine: f"{engine} prompt" for engine in ENGINE_ORDER}
    }

    plan = build_plan(
        selections=("CTH_R1",),
        candidates=candidates,
        config=PipelineConfig(),
        max_workers=3,
    )

    assert plan["selection_rescore_budget_semantics"] == (
        "optimize_vote_rescore_outside_any_budget"
    )
    assert plan["upstream_gepa_omni_commit"] == (
        "e121bfd4762b9c8f32ba4ad12ec3183b79f4f8e1"
    )
    assert plan["selection_rescore_budget_enforced"] is False
    assert plan["selection_rescore_usage_is_reported_separately"] is True
    assert plan["fresh_report_calls"] == 60
    assert plan["green_calls"] == 60
    for removed in (
        "candidate_token_cap",
        "candidate_usd_cap",
        "aggregate_rerank_token_cap",
        "aggregate_rerank_usd_cap",
    ):
        assert removed not in plan


def test_vote_usage_ledger_meters_without_the_removed_caps(tmp_path: Path) -> None:
    ledger = DurableUsageLedger(
        snapshot_path=tmp_path / "usage_ledger.json",
        name="vote-test",
        input_usd_per_million="0.6786",
        output_usd_per_million="1.3572",
    )

    assert ledger.affordable_output_tokens(400_000, 32_768) == 32_768
    reservation = ledger.reserve(
        input_token_upper_bound=400_000,
        max_output_tokens=32_768,
        call_type="vote",
    )
    ledger.commit(reservation, total_tokens=425_000, cost_usd="0.50")

    snapshot = ledger.snapshot()
    assert snapshot["budget_enforced"] is False
    assert snapshot["used_tokens"] == 425_000
    assert snapshot["used_cost_usd"] == "0.50"
    assert "token_limit" not in snapshot
    assert "cost_limit_usd" not in snapshot


def test_rerank_preflight_accepts_only_a_live_price_decrease() -> None:
    model = ModelConfig(
        provider="GMICloud",
        context_window=1_048_576,
        input_usd_per_million=0.6786,
        output_usd_per_million=1.3572,
    )
    payload = _endpoint_payload(prompt="0.0000006612", completion="0.0000013224")
    client = OpenRouterClient(
        model,
        metadata_transport=lambda _url, _timeout: payload,
    )

    result = preflight_with_registered_price_ceiling(client)

    assert result["pricing_policy"] == "live_not_above_phase1_registered_ceiling"
    assert result["live_input_usd_per_million"] == "0.6612000000"
    assert result["registered_input_usd_per_million"] == "0.6786"


def test_rerank_preflight_rejects_a_live_price_increase() -> None:
    model = ModelConfig(
        provider="GMICloud",
        context_window=1_048_576,
        input_usd_per_million=0.6786,
        output_usd_per_million=1.3572,
    )
    payload = _endpoint_payload(prompt="0.0000007000", completion="0.0000014000")
    client = OpenRouterClient(
        model,
        metadata_transport=lambda _url, _timeout: payload,
    )

    with pytest.raises(OpenRouterResponseError, match="exceeds"):
        preflight_with_registered_price_ceiling(client)


def _evaluate(tmp_path: Path, report_client, green_client, *, audit_only: bool = False):
    return evaluate_candidate(
        output_root=tmp_path,
        selection=_selection(),
        engine="gepa",
        prompt="Prompt",
        report_client=report_client,
        green_client=green_client,
        config=PipelineConfig(),
        max_transient_retries=0,
        retry_seconds=0.0,
        audit_only=audit_only,
    )


def test_green_failure_preserves_paid_report_for_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "scripts.rerank_phase1_composite.rouge_l_f1",
        lambda _reference, _hypothesis: 0.6,
    )
    first_report_client = FakeReportClient()
    with pytest.raises(RuntimeError, match="synthetic GREEN failure"):
        _evaluate(tmp_path, first_report_client, FakeGreen(fail_first=True))

    assert first_report_client.calls == 1
    report_path = (
        tmp_path
        / "evaluations/CTH_R1/gepa/reports/cth_train_r1_000001.json"
    )
    score_path = (
        tmp_path
        / "evaluations/CTH_R1/gepa/scores/cth_train_r1_000001.json"
    )
    assert report_path.is_file()
    assert not score_path.exists()

    resumed_report_client = FakeReportClient()
    result = _evaluate(tmp_path, resumed_report_client, FakeGreen())
    assert resumed_report_client.calls == 1  # only the second record was generated
    assert result["status"] == "complete"
    assert result["num_examples"] == 2
    assert len(result["per_example"]) == 2
    usage = result["selection_rescore_usage"]
    assert usage["budget_enforced"] is False
    assert usage["used_tokens"] == 30
    assert usage["used_usd"] == "0.002"
    assert usage["completed_calls"] == 2
    assert "token_limit" not in usage
    assert "cost_limit_usd" not in usage

    audited = _evaluate(tmp_path, None, None, audit_only=True)
    assert audited["mean_composite"] == result["mean_composite"]
    assert audited["selection_rescore_usage"]["used_tokens"] == 30


def test_audit_only_refuses_missing_artifacts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _evaluate(tmp_path, None, None, audit_only=True)


def test_decision_uses_composite_argmax_and_declared_tie_order(tmp_path: Path) -> None:
    prompts = {engine: f"{engine} prompt" for engine in ENGINE_ORDER}

    def result(engine: str, score: float) -> dict:
        return {
            "mean_green": score,
            "mean_rouge_l_f1": score,
            "mean_composite": score,
            "num_examples": 20,
            "empty_report_count": 0,
            "length_finish_count": 0,
            "selection_rescore_usage": {
                "used_tokens": 100,
                "used_usd": "0.01",
                "unknown_dispatch_token_upper_bound": 0,
                "unknown_dispatch_cost_usd_upper_bound": "0",
            },
        }

    results = {
        "gepa": result("gepa", 0.7),
        "autoresearch": result("autoresearch", 0.9),
        "meta_harness": result("meta_harness", 0.8),
    }
    decision = write_decision(
        output_root=tmp_path,
        selection="CTH_R1",
        prompts=prompts,
        results=results,
        config=PipelineConfig(),
    )
    assert decision["winner"] == "autoresearch"
    assert decision["equation"] == EQUATION
    assert (
        tmp_path / "phase2_handoff/CTH_R1/composite_decisions/CTH_R1.json"
    ).is_file()

    tied = {engine: result(engine, 0.8) for engine in ENGINE_ORDER}
    decision = write_decision(
        output_root=tmp_path,
        selection="CTH_R1",
        prompts=prompts,
        results=tied,
        config=PipelineConfig(),
    )
    assert decision["winner"] == "gepa"


def test_decision_refuses_incomplete_candidate_set(tmp_path: Path) -> None:
    prompts = {engine: f"{engine} prompt" for engine in ENGINE_ORDER}
    with pytest.raises(RerankError, match="all three engines"):
        write_decision(
            output_root=tmp_path,
            selection="CTH_R1",
            prompts=prompts,
            results={"gepa": {}},
            config=PipelineConfig(),
        )


def test_global_handoff_zip_extracts_directly_into_campaign_base(tmp_path: Path) -> None:
    decisions = {}
    for selection in (
        "CTH_R1",
        "CTH_R2",
        "CTH_R3",
        "CTH_R4",
        "CXR_R1",
        "CXR_R2",
        "CXR_R3",
        "CXR_R4",
    ):
        decision = {
            "winner": "gepa",
            "winner_candidate_sha256": f"sha-{selection}",
            "scores": {
                engine: {
                    "mean_green": 0.8,
                    "mean_rouge_l_f1": 0.6,
                    "mean_composite": 0.7,
                    "num_examples": 20,
                    "observed_rescore_tokens": 100,
                    "observed_rescore_usd": "0.01",
                    "unknown_dispatch_token_upper_bound": 0,
                    "unknown_dispatch_cost_usd_upper_bound": "0",
                }
                for engine in ENGINE_ORDER
            },
        }
        decisions[selection] = decision
        decision_path = (
            tmp_path / "phase2_handoff" / selection / "composite_decisions" / f"{selection}.json"
        )
        decision_path.parent.mkdir(parents=True, exist_ok=True)
        decision_path.write_text(json.dumps(decision), encoding="utf-8")
    (tmp_path / "rerank_manifest.json").write_text("{}", encoding="utf-8")

    handoff = _write_global_outputs(tmp_path, decisions)
    audit = json.loads((tmp_path / "rerank_audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "pass"
    assert audit["candidate_count"] == 24
    assert audit["evaluated_candidate_example_rows"] == 480

    with zipfile.ZipFile(handoff) as archive:
        names = set(archive.namelist())
    assert "CTH_R1/composite_decisions/CTH_R1.json" in names
    assert "CXR_R4/composite_decisions/CXR_R4.json" in names
    assert "rerank_metadata/rerank_audit.json" in names
    assert not any(name.startswith("phase2_handoff/") for name in names)
