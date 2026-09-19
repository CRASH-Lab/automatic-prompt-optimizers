from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json

import pytest

from radiology_omni.budget import BudgetExceeded, StageLedger
from radiology_omni.checkpoint import CheckpointStore, atomic_write_json, read_json
from radiology_omni.config import BudgetConfig, ModelConfig, PipelineConfig
from radiology_omni.openrouter import OpenRouterClient, OpenRouterResponseError


def test_default_configuration_is_four_million_for_the_complete_campaign() -> None:
    config = PipelineConfig()

    assert config.model.model == "deepseek/deepseek-v4-pro"
    assert config.model.temperature == 0.7
    assert config.model.top_p == 0.9
    assert config.model.proposer_max_tokens == 32_768
    assert config.model.report_max_tokens == 512
    assert config.model.provider == "DeepSeek"
    assert config.model.allow_fallbacks is False
    assert config.budget.campaign_tokens == 4_000_000
    assert config.budget.campaign_usd == 3.5
    assert config.budget.per_selection_tokens == 500_000
    assert config.budget.per_selection_usd == 0.4375
    assert config.budget.per_engine_stage_tokens == 125_000
    assert config.budget.per_engine_stage_usd == 0.109375
    assert config.budget.minimum_stage_tokens == 106_250
    assert config.budget.total_for(1) == (500_000, Decimal("0.4375"))
    assert config.budget.total_for(8) == (4_000_000, Decimal("3.5000"))
    assert config.budget.max_evals == 1_000_000


@pytest.mark.parametrize("minimum", [0, -1, 125_001])
def test_minimum_stage_tokens_must_fit_inside_the_hard_cap(minimum: int) -> None:
    with pytest.raises(ValueError, match="minimum_stage_tokens"):
        BudgetConfig(minimum_stage_tokens=minimum).validate_for(1)


def test_checked_in_json_is_the_exact_runtime_configuration() -> None:
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "omni_radiology_deepseek_v4pro_4m_total.json"
    )
    loaded = PipelineConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert loaded == PipelineConfig()
    assert loaded.to_dict() == json.loads(path.read_text(encoding="utf-8"))


def test_streamlake_runtime_configuration_is_recalibrated_for_four_million_total() -> None:
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "omni_radiology_deepseek_v4pro_streamlake_4m_total.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    loaded = PipelineConfig.from_dict(payload)

    assert loaded.to_dict() == payload
    assert loaded.model.model == "deepseek/deepseek-v4-pro"
    assert loaded.model.provider == "StreamLake"
    assert loaded.model.context_window == 1_024_000
    assert loaded.model.input_usd_per_million == 0.472758
    assert loaded.model.output_usd_per_million == 0.945516
    assert loaded.model.temperature == 0.7
    assert loaded.model.top_p == 0.9
    assert loaded.budget.campaign_tokens == 4_000_000
    assert loaded.budget.campaign_usd == 3.8
    assert loaded.budget.per_engine_stage_tokens == 125_000
    assert loaded.budget.minimum_stage_tokens == 106_250
    assert loaded.budget.per_engine_stage_usd == 0.11875
    assert loaded.budget.per_selection_tokens == 500_000
    assert loaded.budget.per_selection_usd == 0.475
    assert loaded.budget.max_evals == 1_000_000
    assert loaded.budget.total_for(8) == (4_000_000, Decimal("3.800"))


def test_gmicloud_runtime_configuration_keeps_usd_cap_nonbinding() -> None:
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "omni_radiology_deepseek_v4pro_gmicloud_4m_total.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    loaded = PipelineConfig.from_dict(payload)

    assert loaded.to_dict() == payload
    assert loaded.budget.total_for(8) == (4_000_000, Decimal("9.6000"))
    worst_case_stage_cost = (
        Decimal(loaded.budget.per_engine_stage_tokens)
        * Decimal(str(loaded.model.output_usd_per_million))
        / Decimal(1_000_000)
    )
    assert Decimal(str(loaded.budget.per_engine_stage_usd)) >= worst_case_stage_cost


def test_configuration_rejects_four_million_per_selection_regression() -> None:
    with pytest.raises(ValueError, match="campaign token budget"):
        PipelineConfig(
            budget=BudgetConfig(
                campaign_tokens=4_000_000,
                campaign_usd=28.0,
                per_selection_tokens=4_000_000,
                per_selection_usd=3.5,
                per_engine_stage_tokens=1_000_000,
                per_engine_stage_usd=0.875,
                minimum_stage_tokens=850_000,
            )
        )


def test_ledger_commits_native_total_without_double_counting_reasoning(tmp_path) -> None:
    log = tmp_path / "usage.jsonl"
    ledger = StageLedger(1_000, "1", jsonl_path=log)
    reservation = ledger.reserve(
        input_token_upper_bound=200,
        max_output_tokens=300,
        call_type="proposer",
        metadata={"api_key": "sk-or-secret", "selection": "CXR_R1"},
    )

    ledger.commit(
        reservation,
        {
            "prompt_tokens": 120,
            "completion_tokens": 180,
            "reasoning_tokens": 100,
            "total_tokens": 300,
            "cost": "0.0002",
        },
    )

    assert ledger.used_tokens == 300
    assert ledger.used_cost_usd == Decimal("0.0002")
    assert ledger.reserved_tokens == 0
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert records[-1]["total_tokens"] == 300
    assert records[-1]["reasoning_tokens"] == 100
    assert "sk-or-secret" not in log.read_text(encoding="utf-8")


def test_failed_request_rollback_releases_all_reserved_budget() -> None:
    ledger = StageLedger(1_000, "1")
    reservation = ledger.reserve(
        input_token_upper_bound=100,
        max_output_tokens=200,
        call_type="proposer",
    )
    ledger.rollback(reservation, reason="test")

    assert ledger.remaining_tokens == 1_000
    assert ledger.used_tokens == 0


def test_parallel_reservations_cannot_oversubscribe_stage() -> None:
    ledger = StageLedger(
        1_000,
        "100",
        input_usd_per_million=0,
        output_usd_per_million=0,
    )

    def attempt() -> bool:
        try:
            ledger.reserve(
                input_token_upper_bound=50,
                max_output_tokens=200,
                call_type="parallel",
            )
            return True
        except BudgetExceeded:
            return False

    with ThreadPoolExecutor(max_workers=12) as executor:
        accepted = list(executor.map(lambda _: attempt(), range(12)))

    assert sum(accepted) == 4
    assert ledger.reserved_tokens == 1_000
    assert ledger.remaining_tokens == 0


def test_snapshot_restore_can_release_stale_inflight_reservations() -> None:
    ledger = StageLedger(1_000, "1", name="gepa:CXR_R1")
    completed = ledger.reserve(
        input_token_upper_bound=100, max_output_tokens=100, call_type="proposer"
    )
    ledger.commit(completed, total_tokens=80, cost_usd="0.0001")
    ledger.reserve(input_token_upper_bound=50, max_output_tokens=50, call_type="inflight")

    restored = StageLedger.from_snapshot(ledger.snapshot(), release_inflight=True)

    assert restored.used_tokens == 80
    assert restored.reserved_tokens == 0
    assert restored.remaining_tokens == 920


def test_openrouter_client_accounts_native_usage_and_normalizes_tool_calls() -> None:
    captured: dict[str, object] = {}

    def fake_transport(url, headers, body, timeout):
        captured.update(url=url, headers=headers, payload=json.loads(body), timeout=timeout)
        return {
            "id": "generation-1",
            "model": "deepseek/deepseek-v4-pro",
            "provider": "DeepSeek",
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {"name": "write_candidate", "arguments": {"text": "x"}},
                            }
                        ],
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 75,
                "total_tokens": 175,
                "cost": 0.0001,
                "completion_tokens_details": {"reasoning_tokens": 50},
            },
        }

    ledger = StageLedger(10_000, "1")
    client = OpenRouterClient(api_key="sk-or-test", transport=fake_transport)
    response = client.complete(
        [{"role": "user", "content": "Improve the prompt"}],
        max_tokens=500,
        ledger=ledger,
        call_type="autoresearch_agent",
        tools=[{"type": "function", "function": {"name": "write_candidate"}}],
    )

    assert response.content == ""
    assert response.tool_calls[0].name == "write_candidate"
    assert json.loads(response.tool_calls[0].arguments) == {"text": "x"}
    assert response.usage.total_tokens == 175
    assert response.usage.reasoning_tokens == 50
    assert ledger.used_tokens == 175
    payload = captured["payload"]
    assert payload["temperature"] == 0.7
    assert payload["top_p"] == 0.9
    assert payload["provider"] == {
        "only": ["DeepSeek"],
        "allow_fallbacks": False,
        "require_parameters": True,
    }
    assert captured["headers"]["Authorization"] == "Bearer sk-or-test"


def test_openrouter_invalid_response_forfeits_reservation_conservatively() -> None:
    ledger = StageLedger(10_000, "1")
    client = OpenRouterClient(
        api_key="sk-or-test",
        transport=lambda *_: {"choices": [{"message": {"content": "x"}}]},
    )

    with pytest.raises(OpenRouterResponseError, match="total_tokens"):
        client.complete(
            [{"role": "user", "content": "x"}],
            max_tokens=100,
            ledger=ledger,
            call_type="test",
        )

    assert ledger.used_tokens > 0
    assert ledger.reserved_tokens == 0
    assert ledger.snapshot()["forfeited_calls"] == 1


def test_openrouter_clamps_completion_to_the_remaining_stage_budget() -> None:
    sent: dict[str, object] = {}

    def fake_transport(_url, _headers, body, _timeout):
        sent.update(json.loads(body))
        return {
            "provider": "DeepSeek",
            "choices": [{"message": {"content": "candidate"}}],
            "usage": {
                "prompt_tokens": 40,
                "completion_tokens": 60,
                "total_tokens": 100,
                "cost": 0.0001,
            },
        }

    # token_limit is deliberately tight relative to the tiny request payload's
    # own estimated input-token bound (tiktoken-based, not raw byte length --
    # see budget.py), so the requested 900 output tokens cannot all fit and
    # must be clamped down.
    ledger = StageLedger(200, "1")
    client = OpenRouterClient(api_key="sk-or-test", transport=fake_transport)
    client.complete(
        [{"role": "user", "content": "x"}],
        max_tokens=900,
        ledger=ledger,
        call_type="near_limit",
    )

    assert 0 < sent["max_tokens"] < 900
    assert ledger.used_tokens == 100


def test_openrouter_free_preflight_verifies_exact_first_party_route() -> None:
    endpoint = {
        "provider_name": "DeepSeek",
        "status": 0,
        "context_length": 1_048_576,
        "max_completion_tokens": 384_000,
        "supported_parameters": [
            "max_tokens", "temperature", "top_p", "tools", "tool_choice", "reasoning_effort"
        ],
        "pricing": {"prompt": "0.000000435", "completion": "0.00000087"},
    }
    client = OpenRouterClient(
        api_key="sk-or-test",
        metadata_transport=lambda _url, _timeout: {
            "data": {"id": "deepseek/deepseek-v4-pro", "endpoints": [endpoint]}
        },
    )

    result = client.preflight()

    assert result["provider"] == "DeepSeek"
    assert result["context_length"] == 1_048_576
    assert result["input_usd_per_million"] == "0.435000000"


def test_openrouter_free_preflight_verifies_streamlake_route() -> None:
    endpoint = {
        "provider_name": "StreamLake",
        "status": 0,
        "context_length": 1_024_000,
        "max_completion_tokens": 384_000,
        "supported_parameters": [
            "max_tokens", "temperature", "top_p", "tools", "tool_choice", "reasoning_effort"
        ],
        "pricing": {
            "prompt": "0.000000472758",
            "completion": "0.000000945516",
        },
    }
    config = ModelConfig(
        provider="StreamLake",
        context_window=1_024_000,
        input_usd_per_million=0.472758,
        output_usd_per_million=0.945516,
    )
    client = OpenRouterClient(
        config,
        api_key="sk-or-test",
        metadata_transport=lambda _url, _timeout: {
            "data": {"id": "deepseek/deepseek-v4-pro", "endpoints": [endpoint]}
        },
    )

    result = client.preflight()

    assert result["provider"] == "StreamLake"
    assert result["context_length"] == 1_024_000
    assert result["max_completion_tokens"] == 384_000
    assert result["input_usd_per_million"] == "0.472758000000"
    assert result["output_usd_per_million"] == "0.945516000000"


def test_openrouter_preflight_fails_when_live_price_changes() -> None:
    endpoint = {
        "provider_name": "DeepSeek",
        "status": 0,
        "context_length": 1_048_576,
        "max_completion_tokens": 384_000,
        "supported_parameters": [
            "max_tokens", "temperature", "top_p", "tools", "tool_choice", "reasoning_effort"
        ],
        "pricing": {"prompt": "0.000000500", "completion": "0.00000087"},
    }
    client = OpenRouterClient(
        api_key="sk-or-test",
        metadata_transport=lambda _url, _timeout: {
            "data": {"id": "deepseek/deepseek-v4-pro", "endpoints": [endpoint]}
        },
    )

    with pytest.raises(OpenRouterResponseError, match="pricing differs"):
        client.preflight()


def test_openrouter_preflight_accepts_unpublished_completion_limit() -> None:
    endpoint = {
        "provider_name": "GMICloud",
        "status": 0,
        "context_length": 1_048_576,
        "max_completion_tokens": None,
        "supported_parameters": [
            "max_tokens", "temperature", "top_p", "tools", "tool_choice", "reasoning_effort"
        ],
        "pricing": {"prompt": "0.0000006786", "completion": "0.0000013572"},
    }
    config = ModelConfig(
        provider="GMICloud",
        context_window=1_048_576,
        input_usd_per_million=0.6786,
        output_usd_per_million=1.3572,
    )
    client = OpenRouterClient(
        config,
        api_key="sk-or-test",
        metadata_transport=lambda _url, _timeout: {
            "data": {"id": "deepseek/deepseek-v4-pro", "endpoints": [endpoint]}
        },
    )

    result = client.preflight()

    assert result["provider"] == "GMICloud"
    assert result["max_completion_tokens"] is None


def test_atomic_checkpoint_and_completion_markers_redact_credentials(tmp_path) -> None:
    path = atomic_write_json(
        tmp_path / "state.json",
        {"step": 2, "openrouter_api_key": "sk-or-secret"},
    )
    assert read_json(path) == {"openrouter_api_key": "[REDACTED]", "step": 2}

    store = CheckpointStore(tmp_path / "run")
    store.save("phase1/CXR_R1/state", {"candidate": "prompt"})
    store.mark_complete("phase1/CXR_R1/gepa", {"score": 0.7})

    assert store.load("phase1/CXR_R1/state")["candidate"] == "prompt"
    assert store.is_complete("phase1/CXR_R1/gepa")
    assert store.completion("phase1/CXR_R1/gepa")["metadata"]["score"] == 0.7
    with pytest.raises(ValueError):
        store.save("../escape", {})
