"""Create compact, reproducible usage tables for a completed Omni campaign.

The completed stage ledgers are authoritative for budget accounting.  The
append-only ``usage.jsonl`` files are summarized separately because recovery
can leave a reserved event without a terminal event, or conservatively
reclassify an observed response as a forfeiture in the final ledger.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
from typing import Any, Iterable


EXPECTED_SELECTIONS = (
    "CTH_R1",
    "CTH_R2",
    "CTH_R3",
    "CTH_R4",
    "CXR_R1",
    "CXR_R2",
    "CXR_R3",
    "CXR_R4",
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def decimal_string(value: Decimal) -> str:
    return format(value, "f")


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_csv(path: Path, rows: list[dict[str, Any]], fields: Iterable[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def add_numeric(target: dict[str, Any], source: dict[str, Any]) -> None:
    integer_fields = (
        "stage_count",
        "token_cap",
        "charged_tokens",
        "ledger_completed_calls",
        "ledger_forfeited_calls",
        "ledger_rolled_back_calls",
        "ledger_open_reservations",
        "event_reservations",
        "event_committed",
        "event_forfeited",
        "event_missing_terminal",
        "event_prompt_tokens",
        "event_completion_tokens",
        "event_reasoning_tokens",
        "event_cached_tokens",
        "event_committed_total_tokens",
        "event_forfeited_tokens",
        "accounted_prompt_tokens",
        "accounted_completion_tokens",
        "accounted_reasoning_tokens",
        "accounted_cached_tokens",
        "accounted_committed_tokens",
        "accounted_forfeited_tokens",
        "reclassified_committed_events",
    )
    for field in integer_fields:
        target[field] = int(target.get(field, 0)) + int(source.get(field, 0))
    for field in (
        "usd_cap",
        "charged_usd",
        "event_committed_usd",
        "event_forfeited_usd",
        "accounted_committed_usd",
        "accounted_forfeited_usd",
    ):
        value = Decimal(str(target.get(field, "0"))) + Decimal(str(source.get(field, "0")))
        target[field] = decimal_string(value)


def summarize_stage(stage_dir: Path, campaign_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ledger_path = stage_dir / "ledger.json"
    audit_path = stage_dir / "stage_audit.json"
    usage_path = stage_dir / "usage.jsonl"
    ledger = load_json(ledger_path)
    audit = load_json(audit_path)
    events = load_jsonl(usage_path)

    selection = str(audit["selection"])
    phase = str(audit["phase"])
    engine = str(audit["engine"])
    statuses = Counter(str(event.get("status", "")) for event in events)
    reservations = {
        str(event["reservation"]["id"]): event
        for event in events
        if event.get("status") == "reserved"
    }
    terminal_ids = {
        str(event["reservation_id"])
        for event in events
        if event.get("status") in {"committed", "forfeited"}
    }
    missing_terminal = sorted(set(reservations) - terminal_ids)

    committed = [event for event in events if event.get("status") == "committed"]
    forfeited = [event for event in events if event.get("status") == "forfeited"]

    # Reconcile recovery history to the finalized ledger.  A crashed request
    # can have no terminal usage event and is then charged at its reservation.
    # A response written just before a crash can also be conservatively
    # reclassified from its observed usage to the original reservation.
    normalized_committed = list(committed)
    normalized_forfeited = list(forfeited)
    for reservation_id in missing_terminal:
        reservation = reservations[reservation_id]["reservation"]
        normalized_forfeited.append(
            {
                "reservation_id": reservation_id,
                "call_type": reservation.get("call_type", "unknown"),
                "total_tokens": int(reservation.get("reserved_tokens", 0)),
                "cost_usd": str(reservation.get("reserved_cost_usd", "0")),
                "synthetic_recovery_forfeit": True,
            }
        )

    reclassified_commits: list[dict[str, Any]] = []
    commits_to_reclassify = len(normalized_committed) - int(ledger["completed_calls"])
    if commits_to_reclassify < 0:
        raise RuntimeError(f"Ledger has more completed calls than usage history: {ledger_path}")
    for _ in range(commits_to_reclassify):
        current_tokens = sum(int(event.get("total_tokens", 0)) for event in normalized_committed)
        current_tokens += sum(int(event.get("total_tokens", 0)) for event in normalized_forfeited)
        current_usd = sum(
            (Decimal(str(event.get("cost_usd", "0"))) for event in normalized_committed),
            Decimal("0"),
        )
        current_usd += sum(
            (Decimal(str(event.get("cost_usd", "0"))) for event in normalized_forfeited),
            Decimal("0"),
        )
        needed_tokens = int(ledger["used_tokens"]) - current_tokens
        needed_usd = Decimal(str(ledger["used_cost_usd"])) - current_usd
        match: dict[str, Any] | None = None
        for event in normalized_committed:
            reservation = reservations[str(event["reservation_id"])]["reservation"]
            token_delta = int(reservation.get("reserved_tokens", 0)) - int(
                event.get("total_tokens", 0)
            )
            usd_delta = Decimal(str(reservation.get("reserved_cost_usd", "0"))) - Decimal(
                str(event.get("cost_usd", "0"))
            )
            if token_delta == needed_tokens and usd_delta == needed_usd:
                match = event
                break
        if match is None:
            raise RuntimeError(f"Could not reconcile finalized recovery ledger: {ledger_path}")
        normalized_committed.remove(match)
        reservation = reservations[str(match["reservation_id"])]["reservation"]
        normalized_forfeited.append(
            {
                "reservation_id": match["reservation_id"],
                "call_type": reservation.get("call_type", "unknown"),
                "total_tokens": int(reservation.get("reserved_tokens", 0)),
                "cost_usd": str(reservation.get("reserved_cost_usd", "0")),
                "reclassified_recovery_forfeit": True,
            }
        )
        reclassified_commits.append(match)

    if len(normalized_committed) != int(ledger["completed_calls"]):
        raise RuntimeError(f"Completed-call reconciliation failed: {ledger_path}")
    if len(normalized_forfeited) != int(ledger["forfeited_calls"]):
        raise RuntimeError(f"Forfeited-call reconciliation failed: {ledger_path}")
    normalized_tokens = sum(
        int(event.get("total_tokens", 0))
        for event in normalized_committed + normalized_forfeited
    )
    normalized_usd = sum(
        (
            Decimal(str(event.get("cost_usd", "0")))
            for event in normalized_committed + normalized_forfeited
        ),
        Decimal("0"),
    )
    if normalized_tokens != int(ledger["used_tokens"]):
        raise RuntimeError(f"Token reconciliation failed: {ledger_path}")
    if normalized_usd != Decimal(str(ledger["used_cost_usd"])):
        raise RuntimeError(f"Cost reconciliation failed: {ledger_path}")
    stage_row: dict[str, Any] = {
        "selection": selection,
        "phase": phase,
        "engine": engine,
        "stage_count": 1,
        "token_cap": int(ledger["token_limit"]),
        "usd_cap": str(ledger["cost_limit_usd"]),
        "charged_tokens": int(ledger["used_tokens"]),
        "charged_usd": str(ledger["used_cost_usd"]),
        "token_utilization": int(ledger["used_tokens"]) / int(ledger["token_limit"]),
        "usd_utilization": float(
            Decimal(str(ledger["used_cost_usd"]))
            / Decimal(str(ledger["cost_limit_usd"]))
        ),
        "within_required_token_band": bool(audit["within_required_token_band"]),
        "ledger_completed_calls": int(ledger["completed_calls"]),
        "ledger_forfeited_calls": int(ledger["forfeited_calls"]),
        "ledger_rolled_back_calls": int(ledger["rolled_back_calls"]),
        "ledger_open_reservations": len(ledger.get("reservations", [])),
        "event_reservations": statuses["reserved"],
        "event_committed": statuses["committed"],
        "event_forfeited": statuses["forfeited"],
        "event_missing_terminal": len(missing_terminal),
        "event_prompt_tokens": sum(int(event.get("prompt_tokens", 0)) for event in committed),
        "event_completion_tokens": sum(
            int(event.get("completion_tokens", 0)) for event in committed
        ),
        "event_reasoning_tokens": sum(
            int(event.get("reasoning_tokens", 0)) for event in committed
        ),
        "event_cached_tokens": sum(int(event.get("cached_tokens", 0)) for event in committed),
        "event_committed_total_tokens": sum(
            int(event.get("total_tokens", 0)) for event in committed
        ),
        "event_forfeited_tokens": sum(
            int(event.get("total_tokens", 0)) for event in forfeited
        ),
        "event_committed_usd": decimal_string(
            sum((Decimal(str(event.get("cost_usd", "0"))) for event in committed), Decimal("0"))
        ),
        "event_forfeited_usd": decimal_string(
            sum((Decimal(str(event.get("cost_usd", "0"))) for event in forfeited), Decimal("0"))
        ),
        "accounted_prompt_tokens": sum(
            int(event.get("prompt_tokens", 0)) for event in normalized_committed
        ),
        "accounted_completion_tokens": sum(
            int(event.get("completion_tokens", 0)) for event in normalized_committed
        ),
        "accounted_reasoning_tokens": sum(
            int(event.get("reasoning_tokens", 0)) for event in normalized_committed
        ),
        "accounted_cached_tokens": sum(
            int(event.get("cached_tokens", 0)) for event in normalized_committed
        ),
        "accounted_committed_tokens": sum(
            int(event.get("total_tokens", 0)) for event in normalized_committed
        ),
        "accounted_committed_usd": decimal_string(
            sum(
                (Decimal(str(event.get("cost_usd", "0"))) for event in normalized_committed),
                Decimal("0"),
            )
        ),
        "accounted_forfeited_tokens": sum(
            int(event.get("total_tokens", 0)) for event in normalized_forfeited
        ),
        "accounted_forfeited_usd": decimal_string(
            sum(
                (Decimal(str(event.get("cost_usd", "0"))) for event in normalized_forfeited),
                Decimal("0"),
            )
        ),
        "reclassified_committed_events": len(reclassified_commits),
        "model": ";".join(sorted({str(event.get("model")) for event in committed if event.get("model")})),
        "provider": ";".join(
            sorted({str(event.get("provider")) for event in committed if event.get("provider")})
        ),
        "ledger_path": ledger_path.relative_to(campaign_root).as_posix(),
        "usage_path": usage_path.relative_to(campaign_root).as_posix(),
    }

    by_type: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "reservations": 0,
            "reserved_tokens": 0,
            "reserved_usd": Decimal("0"),
            "committed_calls": 0,
            "committed_tokens": 0,
            "committed_usd": Decimal("0"),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cached_tokens": 0,
            "forfeited_calls": 0,
            "forfeited_tokens": 0,
            "forfeited_usd": Decimal("0"),
        }
    )
    for event in events:
        status = str(event.get("status", ""))
        if status == "reserved":
            reservation = event["reservation"]
            call_type = str(reservation.get("call_type", "unknown"))
            row = by_type[call_type]
            row["reservations"] += 1
            row["reserved_tokens"] += int(reservation.get("reserved_tokens", 0))
            row["reserved_usd"] += Decimal(str(reservation.get("reserved_cost_usd", "0")))
    for event in normalized_committed:
        row = by_type[str(event.get("call_type", "unknown"))]
        row["committed_calls"] += 1
        row["committed_tokens"] += int(event.get("total_tokens", 0))
        row["committed_usd"] += Decimal(str(event.get("cost_usd", "0")))
        for field in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens"):
            row[field] += int(event.get(field, 0))
    for event in normalized_forfeited:
        row = by_type[str(event.get("call_type", "unknown"))]
        row["forfeited_calls"] += 1
        row["forfeited_tokens"] += int(event.get("total_tokens", 0))
        row["forfeited_usd"] += Decimal(str(event.get("cost_usd", "0")))

    call_type_rows: list[dict[str, Any]] = []
    for call_type, values in sorted(by_type.items()):
        call_type_rows.append(
            {
                "selection": selection,
                "phase": phase,
                "engine": engine,
                "call_type": call_type,
                **{
                    key: decimal_string(value) if isinstance(value, Decimal) else value
                    for key, value in values.items()
                },
            }
        )
    return stage_row, call_type_rows


def summarize_rerank(campaign_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    audit = load_json(campaign_root / "rerank_metadata" / "rerank_audit.json")
    winners = load_json(campaign_root / "rerank_metadata" / "winner_summary.json")
    decisions = winners["decisions"]
    score_rows: list[dict[str, Any]] = []
    unknown_dispatches = 0
    for selection in EXPECTED_SELECTIONS:
        decision = decisions[selection]
        for engine, score in decision["scores"].items():
            unknown_tokens = int(score["unknown_dispatch_token_upper_bound"])
            if unknown_tokens:
                unknown_dispatches += 1
            score_rows.append(
                {
                    "selection": selection,
                    "engine": engine,
                    "winner": engine == decision["winner"],
                    "examples": int(score["num_examples"]),
                    "mean_green": score["mean_green"],
                    "mean_rouge_l_f1": score["mean_rouge_l_f1"],
                    "mean_composite": score["mean_composite"],
                    "observed_rescore_tokens": int(score["observed_rescore_tokens"]),
                    "observed_rescore_usd": str(score["observed_rescore_usd"]),
                    "unknown_dispatch_token_upper_bound": unknown_tokens,
                    "unknown_dispatch_cost_usd_upper_bound": str(
                        score["unknown_dispatch_cost_usd_upper_bound"]
                    ),
                }
            )
    summary = {
        "candidate_count": int(audit["candidate_count"]),
        "candidate_example_rows": int(audit["evaluated_candidate_example_rows"]),
        "completed_openrouter_report_calls": int(audit["evaluated_candidate_example_rows"]),
        "local_green_calls": int(audit["evaluated_candidate_example_rows"]),
        "unknown_dispatched_requests": unknown_dispatches,
        "observed_rescore_tokens": int(audit["observed_rescore_tokens"]),
        "observed_rescore_usd": str(audit["observed_rescore_usd"]),
        "unknown_dispatch_token_upper_bound": int(audit["unknown_dispatch_token_upper_bound"]),
        "unknown_dispatch_cost_usd_upper_bound": str(
            audit["unknown_dispatch_cost_usd_upper_bound"]
        ),
        "equation": audit["equation"],
        "budget_semantics": audit["selection_rescore_budget_semantics"],
    }
    return summary, score_rows


def build_summary(campaign_root: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    campaign_root = campaign_root.resolve()
    stage_rows: list[dict[str, Any]] = []
    call_type_rows: list[dict[str, Any]] = []
    for stage_dir in sorted(campaign_root.glob("*/stages/phase*/*/*")):
        if not (stage_dir / "ledger.json").is_file():
            continue
        stage_row, stage_call_types = summarize_stage(stage_dir, campaign_root)
        stage_rows.append(stage_row)
        call_type_rows.extend(stage_call_types)
    if len(stage_rows) != 32:
        raise RuntimeError(f"Expected 32 completed stages, found {len(stage_rows)}")

    aggregates: dict[str, dict[str, Any]] = {
        "optimizer_total": {},
        "phase1": {},
        "phase2": {},
    }
    engine_aggregates: dict[str, dict[str, Any]] = {}
    selection_aggregates: dict[str, dict[str, Any]] = {}
    for row in stage_rows:
        add_numeric(aggregates["optimizer_total"], row)
        add_numeric(aggregates[str(row["phase"])], row)
        engine_key = f"{row['phase']}:{row['engine']}"
        engine_aggregates.setdefault(engine_key, {})
        add_numeric(engine_aggregates[engine_key], row)
        selection = str(row["selection"])
        selection_aggregates.setdefault(selection, {})
        add_numeric(selection_aggregates[selection], row)

    call_type_aggregates: dict[str, dict[str, Any]] = {}
    call_type_integer_fields = (
        "reservations",
        "reserved_tokens",
        "committed_calls",
        "committed_tokens",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "cached_tokens",
        "forfeited_calls",
        "forfeited_tokens",
    )
    call_type_decimal_fields = ("reserved_usd", "committed_usd", "forfeited_usd")
    for row in call_type_rows:
        target = call_type_aggregates.setdefault(str(row["call_type"]), {})
        for field in call_type_integer_fields:
            target[field] = int(target.get(field, 0)) + int(row[field])
        for field in call_type_decimal_fields:
            total = Decimal(str(target.get(field, "0"))) + Decimal(str(row[field]))
            target[field] = decimal_string(total)

    recovery_reconciliations: list[dict[str, Any]] = []
    for row in stage_rows:
        event_accounted_tokens = int(row["event_committed_total_tokens"]) + int(
            row["event_forfeited_tokens"]
        )
        event_accounted_usd = Decimal(str(row["event_committed_usd"])) + Decimal(
            str(row["event_forfeited_usd"])
        )
        token_delta = int(row["charged_tokens"]) - event_accounted_tokens
        usd_delta = Decimal(str(row["charged_usd"])) - event_accounted_usd
        completed_delta = int(row["ledger_completed_calls"]) - int(row["event_committed"])
        forfeited_delta = int(row["ledger_forfeited_calls"]) - int(row["event_forfeited"])
        if token_delta or usd_delta or completed_delta or forfeited_delta:
            recovery_reconciliations.append(
                {
                    "selection": row["selection"],
                    "phase": row["phase"],
                    "engine": row["engine"],
                    "ledger_minus_event_tokens": token_delta,
                    "ledger_minus_event_usd": decimal_string(usd_delta),
                    "ledger_minus_event_completed_calls": completed_delta,
                    "ledger_minus_event_forfeited_calls": forfeited_delta,
                    "event_missing_terminal": row["event_missing_terminal"],
                }
            )

    rerank, rerank_rows = summarize_rerank(campaign_root)
    optimizer = aggregates["optimizer_total"]
    observed_total_tokens = int(optimizer["charged_tokens"]) + int(
        rerank["observed_rescore_tokens"]
    )
    observed_total_usd = Decimal(str(optimizer["charged_usd"])) + Decimal(
        str(rerank["observed_rescore_usd"])
    )
    conservative_total_tokens = observed_total_tokens + int(
        rerank["unknown_dispatch_token_upper_bound"]
    )
    conservative_total_usd = observed_total_usd + Decimal(
        str(rerank["unknown_dispatch_cost_usd_upper_bound"])
    )
    winners = load_json(campaign_root / "rerank_metadata" / "winner_summary.json")
    winner_counts = Counter(
        str(decision["winner"]) for decision in winners["decisions"].values()
    )
    summary = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "campaign_root_name": campaign_root.name,
        "source_identity_sha256": load_json(
            campaign_root / EXPECTED_SELECTIONS[0] / "run_manifest.json"
        ).get("identity_sha256"),
        "selection_count": len(selection_aggregates),
        "stage_count": len(stage_rows),
        "winner_counts": dict(sorted(winner_counts.items())),
        "optimizer_budget_accounting": optimizer,
        "phase_aggregates": {
            "phase1": aggregates["phase1"],
            "phase2": aggregates["phase2"],
        },
        "engine_phase_aggregates": dict(sorted(engine_aggregates.items())),
        "call_type_accounted_aggregates": dict(sorted(call_type_aggregates.items())),
        "selection_aggregates": dict(sorted(selection_aggregates.items())),
        "recovery_reconciliations": recovery_reconciliations,
        "composite_rerank_outside_optimizer_budget": rerank,
        "all_openrouter_accounting": {
            "optimizer_accounted_plus_observed_rerank_tokens": observed_total_tokens,
            "optimizer_accounted_plus_observed_rerank_usd": decimal_string(observed_total_usd),
            "conservative_tokens_including_unknown_rerank_dispatches": conservative_total_tokens,
            "conservative_usd_including_unknown_rerank_dispatches": decimal_string(
                conservative_total_usd
            ),
        },
        "accounting_note": (
            "Completed stage ledgers are authoritative for optimizer budgets. "
            "Append-only usage event fields describe recorded responses and recovery history. "
            "Composite reranking is outside the 4M-token optimizer budget and is reported separately."
        ),
    }
    tables = {
        "stages": sorted(stage_rows, key=lambda row: (row["selection"], row["phase"], row["engine"])),
        "call_types": sorted(
            call_type_rows,
            key=lambda row: (row["selection"], row["phase"], row["engine"], row["call_type"]),
        ),
        "rerank_scores": sorted(rerank_rows, key=lambda row: (row["selection"], row["engine"])),
    }
    return summary, tables


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary, tables = build_summary(args.campaign_root)
    write_json(output_dir / "omni_campaign_stats.json", summary)
    write_csv(
        output_dir / "omni_stage_usage.csv",
        tables["stages"],
        tables["stages"][0].keys(),
    )
    write_csv(
        output_dir / "omni_call_type_usage.csv",
        tables["call_types"],
        tables["call_types"][0].keys(),
    )
    write_csv(
        output_dir / "omni_composite_scores.csv",
        tables["rerank_scores"],
        tables["rerank_scores"][0].keys(),
    )
    print(
        "OMNI_CAMPAIGN_STATS_OK "
        f"stages={summary['stage_count']} "
        f"optimizer_tokens={summary['optimizer_budget_accounting']['charged_tokens']} "
        f"optimizer_usd={summary['optimizer_budget_accounting']['charged_usd']} "
        f"output_dir={output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
