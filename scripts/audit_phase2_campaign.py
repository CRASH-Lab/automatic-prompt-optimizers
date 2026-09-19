"""Validate completed Omni Phase-2 artifacts without reading live ledgers."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path


SELECTIONS = (
    "CTH_R1",
    "CTH_R2",
    "CTH_R3",
    "CTH_R4",
    "CXR_R1",
    "CXR_R2",
    "CXR_R3",
    "CXR_R4",
)
MINIMUM_STAGE_TOKENS = 850_000
STAGE_TOKEN_CAP = 1_000_000
STAGES_PER_SELECTION = 4
SELECTION_TOKEN_CAP = 4_000_000
SELECTION_USD_CAP = Decimal("3.5")


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_campaign(campaign_root: Path) -> dict[str, object]:
    campaign_root = campaign_root.resolve()
    winner_path = campaign_root / "rerank_metadata" / "winner_summary.json"
    winners = _load_json(winner_path)
    decisions = winners.get("decisions")
    if not isinstance(decisions, dict):
        raise RuntimeError(f"Missing decisions mapping: {winner_path}")

    rows: list[dict[str, object]] = []
    aggregate_tokens = 0
    aggregate_usd = Decimal("0")
    prompt_hashes: set[str] = set()
    winner_counts: Counter[str] = Counter()

    for selection in SELECTIONS:
        selection_root = campaign_root / selection
        final_path = (
            selection_root
            / "omni_4m_outputs"
            / selection
            / f"optimized_omni_prompt_{selection}.txt"
        )
        audit_path = selection_root / "budget_audit.json"
        if not final_path.is_file() or final_path.stat().st_size <= 0:
            raise RuntimeError(f"Missing or empty final prompt: {final_path}")
        if not audit_path.is_file():
            raise RuntimeError(f"Missing budget audit: {audit_path}")

        audit = _load_json(audit_path)
        stage_rows = audit.get("stage_token_usage")
        if not isinstance(stage_rows, list) or len(stage_rows) != STAGES_PER_SELECTION:
            raise RuntimeError(f"Expected four stage rows for {selection}")
        if not all(
            audit.get(flag) is True
            for flag in ("topology_complete", "within_budget", "within_required_token_band")
        ):
            raise RuntimeError(f"Failed completion flag for {selection}")
        if int(audit.get("stage_ledgers", 0)) != STAGES_PER_SELECTION:
            raise RuntimeError(f"Wrong stage-ledger count for {selection}")

        stage_tokens = [
            int(row["used_or_conservatively_reserved_tokens"]) for row in stage_rows
        ]
        if any(
            tokens < MINIMUM_STAGE_TOKENS or tokens > STAGE_TOKEN_CAP
            for tokens in stage_tokens
        ):
            raise RuntimeError(f"Out-of-band stage for {selection}: {stage_tokens}")
        selection_tokens = sum(stage_tokens)
        if selection_tokens != int(audit["used_or_conservatively_reserved_tokens"]):
            raise RuntimeError(f"Token total mismatch for {selection}")
        if selection_tokens > SELECTION_TOKEN_CAP:
            raise RuntimeError(f"Selection token cap exceeded for {selection}")

        selection_usd = Decimal(str(audit["used_or_conservatively_reserved_usd"]))
        if selection_usd > SELECTION_USD_CAP:
            raise RuntimeError(f"Selection USD cap exceeded for {selection}")

        decision = decisions.get(selection)
        if not isinstance(decision, dict):
            raise RuntimeError(f"Missing composite decision for {selection}")
        winner = str(decision.get("winner", ""))
        phase2_path = str(stage_rows[-1]["path"])
        phase2_parts = Path(phase2_path).parts
        if len(phase2_parts) < 3 or phase2_parts[0:2] != ("stages", "phase2"):
            raise RuntimeError(f"Invalid Phase-2 path for {selection}: {phase2_path}")
        if phase2_parts[2] != winner:
            raise RuntimeError(
                f"Winner/continuation mismatch for {selection}: {winner} vs {phase2_parts[2]}"
            )

        prompt_bytes = final_path.read_bytes()
        prompt_text = prompt_bytes.decode("utf-8")
        if "\x00" in prompt_text or "\ufffd" in prompt_text:
            raise RuntimeError(f"Invalid prompt text for {selection}")
        prompt_sha256 = hashlib.sha256(prompt_bytes).hexdigest()
        if prompt_sha256 in prompt_hashes:
            raise RuntimeError(f"Duplicate final prompt hash: {selection}")
        prompt_hashes.add(prompt_sha256)
        winner_counts[winner] += 1
        aggregate_tokens += selection_tokens
        aggregate_usd += selection_usd
        rows.append(
            {
                "selection": selection,
                "winner": winner,
                "phase2_tokens": stage_tokens[-1],
                "stage_tokens": stage_tokens,
                "total_tokens": selection_tokens,
                "total_usd": str(selection_usd),
                "prompt_path": final_path.relative_to(campaign_root).as_posix(),
                "prompt_bytes": len(prompt_bytes),
                "prompt_characters": len(prompt_text),
                "prompt_lines": len(prompt_text.splitlines()),
                "prompt_sha256": prompt_sha256,
            }
        )

    aggregate_token_cap = len(SELECTIONS) * SELECTION_TOKEN_CAP
    aggregate_token_minimum = (
        len(SELECTIONS) * STAGES_PER_SELECTION * MINIMUM_STAGE_TOKENS
    )
    aggregate_usd_cap = len(SELECTIONS) * SELECTION_USD_CAP
    if not aggregate_token_minimum <= aggregate_tokens <= aggregate_token_cap:
        raise RuntimeError("Aggregate token total is outside the preregistered range")
    if aggregate_usd > aggregate_usd_cap:
        raise RuntimeError("Aggregate USD cap exceeded")

    return {
        "schema_version": 1,
        "status": "complete",
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "audit_inputs": "final prompts + immutable budget_audit.json files only",
        "selection_metric": winners.get("equation"),
        "selection_count": len(rows),
        "stage_count": len(rows) * STAGES_PER_SELECTION,
        "all_stage_bands_valid": True,
        "all_prompts_nonempty_and_unique": True,
        "aggregate": {
            "tokens": aggregate_tokens,
            "minimum_tokens": aggregate_token_minimum,
            "token_cap": aggregate_token_cap,
            "usd": str(aggregate_usd),
            "usd_cap": str(aggregate_usd_cap),
        },
        "winner_counts": dict(sorted(winner_counts.items())),
        "selections": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = audit_campaign(args.campaign_root)
    output = args.output or args.campaign_root / "phase2_campaign_summary.json"
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    print(
        "PHASE2_CAMPAIGN_AUDIT_OK "
        f"selections={summary['selection_count']} "
        f"stages={summary['stage_count']} "
        f"tokens={summary['aggregate']['tokens']} "
        f"usd={summary['aggregate']['usd']} "
        f"output={output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
