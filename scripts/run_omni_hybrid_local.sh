#!/usr/bin/env bash
# Omni phase1/phase2 controller: local optimization, GREEN deferred to a
# separate matched rerank step (see rerank_phase1_composite.py).
#
# Bash port of the original run_omni_hybrid_local.ps1. Behavior matches the
# PowerShell version: same budget cross-checks, same provider-health polling,
# same underfill/transient-forfeit resume logic, same audit verification.
#
# Requires: jq, curl, python3 (a .venv-omni-local venv with
# requirements-omni-local.txt installed, at <repo_root>/.venv-omni-local).
#
# Usage:
#   ./scripts/run_omni_hybrid_local.sh --phase phase1 --confirm-paid-run
#   ./scripts/run_omni_hybrid_local.sh --phase phase2 --run-all --confirm-paid-run \
#       --selections CTH_R1,CTH_R2,CTH_R3,CTH_R4,CXR_R1,CXR_R2,CXR_R3,CXR_R4

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PHASE="phase1"
ALL_SELECTIONS=(CTH_R1 CTH_R2 CTH_R3 CTH_R4 CXR_R1 CXR_R2 CXR_R3 CXR_R4)
SELECTIONS_CSV=""
CONFIG_PATH="configs/omni_radiology_deepseek_v4pro_4m_total.json"
OUTPUT_BASE="omni_4m_total_campaign"
MAX_UNDERFILL_RESUMES=25
MAX_TRANSIENT_RESUMES=100
MAX_PROVIDER_WAITS=0
RUN_ALL=0
CONFIRM_PAID_RUN=0

usage() {
    cat <<'EOF'
Usage: run_omni_hybrid_local.sh [options]

  --phase {phase1,phase2}        Default: phase1
  --selections A,B,C             Comma-separated subset of the 8 selections.
                                  Default: all eight, in canonical order.
  --config PATH                  Default: configs/omni_radiology_deepseek_v4pro_4m_total.json
  --output-base PATH             Default: omni_4m_total_campaign
  --max-underfill-resumes N      Default: 25
  --max-transient-resumes N      Default: 100
  --max-provider-waits N         Default: 0 (unbounded)
  --run-all                      Process every requested selection, not just the first.
  --confirm-paid-run             Required; this makes real, billed API calls.
  -h, --help                     Show this help.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --phase) PHASE="$2"; shift 2 ;;
        --selections) SELECTIONS_CSV="$2"; shift 2 ;;
        --config) CONFIG_PATH="$2"; shift 2 ;;
        --output-base) OUTPUT_BASE="$2"; shift 2 ;;
        --max-underfill-resumes) MAX_UNDERFILL_RESUMES="$2"; shift 2 ;;
        --max-transient-resumes) MAX_TRANSIENT_RESUMES="$2"; shift 2 ;;
        --max-provider-waits) MAX_PROVIDER_WAITS="$2"; shift 2 ;;
        --run-all) RUN_ALL=1; shift ;;
        --confirm-paid-run) CONFIRM_PAID_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

if [ "$PHASE" != "phase1" ] && [ "$PHASE" != "phase2" ]; then
    echo "--phase must be phase1 or phase2" >&2
    exit 1
fi

if [ -n "$SELECTIONS_CSV" ]; then
    IFS=',' read -r -a SELECTIONS <<< "$SELECTIONS_CSV"
else
    SELECTIONS=("${ALL_SELECTIONS[@]}")
fi
for s in "${SELECTIONS[@]}"; do
    valid=0
    for known in "${ALL_SELECTIONS[@]}"; do
        [ "$s" = "$known" ] && valid=1 && break
    done
    if [ "$valid" -ne 1 ]; then
        echo "Unknown selection: $s (expected one of: ${ALL_SELECTIONS[*]})" >&2
        exit 1
    fi
done

# Upstream GEPA writes model-proposed prompts to text logs. Force UTF-8 so
# valid Unicode (zero-width characters, medical symbols) can't crash a run
# under a non-UTF-8 locale.
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

PYTHON_BIN="$PROJECT_ROOT/.venv-omni-local/bin/python3"
if [ ! -x "$PYTHON_BIN" ]; then
    echo "Missing .venv-omni-local. Create it and install requirements-omni-local.txt first." >&2
    exit 1
fi

case "$CONFIG_PATH" in
    /*) CONFIG="$CONFIG_PATH" ;;
    *) CONFIG="$PROJECT_ROOT/$CONFIG_PATH" ;;
esac
if [ ! -f "$CONFIG" ]; then
    echo "Configuration file is missing: $CONFIG" >&2
    exit 1
fi

if [ "$CONFIRM_PAID_RUN" -ne 1 ]; then
    echo "Paid execution is disabled. Review the plan, then pass --confirm-paid-run explicitly." >&2
    exit 1
fi
if [ -z "${OPENROUTER_API_KEY:-}" ]; then
    echo "OPENROUTER_API_KEY is not set in this shell session." >&2
    exit 1
fi

case "$OUTPUT_BASE" in
    /*) RESOLVED_OUTPUT_BASE="$OUTPUT_BASE" ;;
    *) RESOLVED_OUTPUT_BASE="$PROJECT_ROOT/$OUTPUT_BASE" ;;
esac
mkdir -p "$RESOLVED_OUTPUT_BASE"

DATASET="$PROJECT_ROOT/dataset_jsonl"

# --- Budget cross-checks (fail closed on a malformed/edited config) ---
CAMPAIGN_TOKEN_CAP=$(jq -r '.budget.campaign_tokens' "$CONFIG")
CAMPAIGN_USD_CAP=$(jq -r '.budget.campaign_usd' "$CONFIG")
PER_SELECTION_TOKEN_CAP=$(jq -r '.budget.per_selection_tokens' "$CONFIG")
PER_SELECTION_USD_CAP=$(jq -r '.budget.per_selection_usd' "$CONFIG")
STAGE_TOKEN_CAP=$(jq -r '.budget.per_engine_stage_tokens' "$CONFIG")
STAGE_USD_CAP=$(jq -r '.budget.per_engine_stage_usd' "$CONFIG")
MINIMUM_STAGE_TOKENS=$(jq -r '.budget.minimum_stage_tokens' "$CONFIG")
PHASE1_ENGINE_COUNT=$(jq -r '.budget.phase1_engine_count' "$CONFIG")
CONTINUATION_STAGE_COUNT=$(jq -r '.budget.continuation_stage_count' "$CONFIG")
CONFIGURED_SELECTION_COUNT=$(jq -r '.selections | length' "$CONFIG")

python3_calc() { "$PYTHON_BIN" -c "print($1)"; }
approx_eq() { # $1 $2 -> exit 0 if equal as decimals
    python3_calc "abs(($1) - ($2)) < 1e-9" | grep -qx True
}
is_positive() { # $1 -> exit 0 if > 0 as a decimal
    python3_calc "1 if ($1) > 0 else 0" | grep -qx 1
}

if ! (( STAGE_TOKEN_CAP > 0 )) || ! is_positive "$STAGE_USD_CAP"; then
    echo "The per-stage token and USD caps must be positive." >&2
    exit 1
fi
if (( MINIMUM_STAGE_TOKENS <= 0 )) || (( MINIMUM_STAGE_TOKENS > STAGE_TOKEN_CAP )); then
    echo "The configured minimum stage-token requirement is invalid." >&2
    exit 1
fi
if (( PHASE1_ENGINE_COUNT != 3 )) || (( CONTINUATION_STAGE_COUNT != 1 )); then
    echo "This controller requires the fixed Omni topology: three Phase-1 engines and one continuation." >&2
    exit 1
fi
ALL_STAGE_COUNT=$((PHASE1_ENGINE_COUNT + CONTINUATION_STAGE_COUNT))
if (( CONFIGURED_SELECTION_COUNT != 8 )); then
    echo "The matched campaign requires exactly eight configured selections; found $CONFIGURED_SELECTION_COUNT." >&2
    exit 1
fi
if (( STAGE_TOKEN_CAP * ALL_STAGE_COUNT != PER_SELECTION_TOKEN_CAP )); then
    echo "Per-selection token allocation does not equal its four stage caps." >&2
    exit 1
fi
if (( PER_SELECTION_TOKEN_CAP * CONFIGURED_SELECTION_COUNT != CAMPAIGN_TOKEN_CAP )); then
    echo "Configured selection allocations do not equal the campaign token cap." >&2
    exit 1
fi
if ! approx_eq "$STAGE_USD_CAP * $ALL_STAGE_COUNT" "$PER_SELECTION_USD_CAP"; then
    echo "Per-selection USD allocation does not equal its four stage caps." >&2
    exit 1
fi
if ! approx_eq "$PER_SELECTION_USD_CAP * $CONFIGURED_SELECTION_COUNT" "$CAMPAIGN_USD_CAP"; then
    echo "Configured selection allocations do not equal the campaign USD cap." >&2
    exit 1
fi

if [ "$RUN_ALL" -eq 1 ]; then
    TARGETS=("${SELECTIONS[@]}")
else
    TARGETS=("${SELECTIONS[0]}")
fi
if [ "$PHASE" = "phase1" ]; then
    PHASE_STAGE_COUNT="$PHASE1_ENGINE_COUNT"
else
    PHASE_STAGE_COUNT="$CONTINUATION_STAGE_COUNT"
fi
PHASE_TOKENS=$((PHASE_STAGE_COUNT * STAGE_TOKEN_CAP))
PHASE_USD=$(python3_calc "$PHASE_STAGE_COUNT * $STAGE_USD_CAP")

echo "Omni $PHASE controller"
echo "Phase: $PHASE"
IFS=', '; echo "Selections: ${TARGETS[*]}"; unset IFS
echo "Configuration: $CONFIG"
echo "Complete campaign hard cap: $CAMPAIGN_TOKEN_CAP tokens / \$$CAMPAIGN_USD_CAP"
echo "Maximum per selected item in this command: $PHASE_TOKENS tokens / \$$PHASE_USD"
echo "Required completion band for every optimizer stage: $MINIMUM_STAGE_TOKENS-$STAGE_TOKEN_CAP tokens"
if [ "$PHASE" = "phase1" ]; then
    echo "Engines run serially. Phase 1 uses stemmed ROUGE-L only; GREEN is not loaded or called."
else
    echo "Phase 2 runs only the verified composite winner as one fresh continuation."
fi

charged_selection_tokens() {
    local selection_root="$1" total=0
    while IFS= read -r ledger; do
        local used reservations
        used=$(jq -r '.used_tokens // 0' "$ledger")
        total=$((total + used))
        reservations=$(jq -r '[.reservations[]?.reserved_tokens] | add // 0' "$ledger")
        total=$((total + reservations))
    done < <(find "$selection_root" -name "ledger.json" -type f 2>/dev/null)
    echo "$total"
}

configured_provider_active() {
    local model_id provider_name base_url response
    model_id=$(jq -r '.model.model' "$CONFIG")
    provider_name=$(jq -r '.model.provider' "$CONFIG")
    base_url=$(jq -r '.model.base_url' "$CONFIG" | sed 's:/*$::')
    response=$(curl -fsS --max-time 60 "$base_url/models/$model_id/endpoints" 2>/dev/null) || return 1
    local match_count active
    match_count=$(echo "$response" | jq --arg p "$provider_name" '[.data.endpoints[] | select(.provider_name == $p)] | length')
    [ "$match_count" -eq 1 ] || return 1
    active=$(echo "$response" | jq --arg p "$provider_name" '[.data.endpoints[] | select(.provider_name == $p)][0].status')
    [ "$active" -eq 0 ]
}

completed_phase2_selection() {
    local selection="$1" selection_root="$2"
    local final="$selection_root/omni_4m_outputs/$selection/optimized_omni_prompt_$selection.txt"
    local audit_path="$selection_root/budget_audit.json"
    [ -s "$final" ] || return 1
    [ -f "$audit_path" ] || return 1
    jq -e '
        (.within_budget == true) and
        (.within_required_token_band == true) and
        (.topology_complete == true) and
        (.stage_ledgers == 4) and
        ((.stage_token_usage | length) == 4)
    ' "$audit_path" > /dev/null 2>&1
}

for selection in "${TARGETS[@]}"; do
    OUTPUT_ROOT="$RESOLVED_OUTPUT_BASE/$selection"
    echo ""
    echo "=== $PHASE $selection ==="

    if [ "$PHASE" = "phase2" ] && completed_phase2_selection "$selection" "$OUTPUT_ROOT"; then
        echo "PHASE2_RESUME_SKIP selection=$selection reason=validated_complete_artifacts"
        continue
    fi

    "$PYTHON_BIN" -m radiology_omni plan \
        --workspace-root "$PROJECT_ROOT" \
        --dataset-root "$DATASET" \
        --config "$CONFIG" \
        --selections "$selection" > /dev/null
    if [ $? -ne 0 ]; then
        echo "Plan validation failed for $selection." >&2
        exit 1
    fi

    if [ "$PHASE" = "phase1" ]; then
        RUN_ARGS=(-u -m radiology_omni phase1
            --workspace-root "$PROJECT_ROOT"
            --dataset-root "$DATASET"
            --config "$CONFIG"
            --output-root "$OUTPUT_ROOT"
            --confirm-paid-run
            --selections "$selection"
            --serial-phase1)
    else
        PHASE2_ENTRY="$PROJECT_ROOT/scripts/run_omni_phase2_selection.py"
        RUN_ARGS=(-u "$PHASE2_ENTRY"
            --workspace-root "$PROJECT_ROOT"
            --dataset-root "$DATASET"
            --config "$CONFIG"
            --output-root "$OUTPUT_ROOT"
            --selection "$selection"
            --confirm-paid-run)
    fi

    RESUME_ATTEMPT=0
    TRANSIENT_RESUME_COUNT=0
    AWAITING_PROVIDER_RECOVERY=0
    PROVIDER_RECOVERY_RESUME_COUNT=0

    while true; do
        WAITED_FOR_PROVIDER=0
        while ! configured_provider_active; do
            WAITED_FOR_PROVIDER=1
            PROVIDER_RECOVERY_RESUME_COUNT=$((PROVIDER_RECOVERY_RESUME_COUNT + 1))
            if [ "$MAX_PROVIDER_WAITS" -gt 0 ] && [ "$PROVIDER_RECOVERY_RESUME_COUNT" -gt "$MAX_PROVIDER_WAITS" ]; then
                echo "Provider-recovery retry limit reached for $selection after $PROVIDER_RECOVERY_RESUME_COUNT attempts." >&2
                exit 1
            fi
            LIMIT_LABEL="unbounded"; [ "$MAX_PROVIDER_WAITS" -ne 0 ] && LIMIT_LABEL="$MAX_PROVIDER_WAITS"
            PROVIDER_NAME=$(jq -r '.model.provider' "$CONFIG")
            echo "PROVIDER_INACTIVE_WAIT selection=$selection provider=$PROVIDER_NAME attempt=$PROVIDER_RECOVERY_RESUME_COUNT/$LIMIT_LABEL"
            sleep 15
        done
        [ "$WAITED_FOR_PROVIDER" -eq 1 ] && AWAITING_PROVIDER_RECOVERY=1

        RESUME_ATTEMPT=$((RESUME_ATTEMPT + 1))
        TOKENS_BEFORE=$(charged_selection_tokens "$OUTPUT_ROOT")
        ATTEMPT_STARTED_EPOCH=$(date -u +%s)

        set +e
        "$PYTHON_BIN" "${RUN_ARGS[@]}"
        RUN_EXIT=$?
        set -e
        if [ "$RUN_EXIT" -eq 0 ]; then
            break
        fi

        TOKENS_AFTER=$(charged_selection_tokens "$OUTPUT_ROOT")

        FRESH_UNDERFILL_COUNT=0
        while IFS= read -r audit_file; do
            [ -z "$audit_file" ] && continue
            mtime=$(stat -f %m "$audit_file" 2>/dev/null || stat -c %Y "$audit_file" 2>/dev/null)
            [ "$mtime" -lt "$ATTEMPT_STARTED_EPOCH" ] && continue
            within=$(jq -r '.within_required_token_band' "$audit_file")
            [ "$within" = "false" ] && FRESH_UNDERFILL_COUNT=$((FRESH_UNDERFILL_COUNT + 1)) && \
                echo "UNDERFILL_RESUME selection=$selection engine=$(jq -r '.engine' "$audit_file") tokens=$(jq -r '.used_or_conservatively_reserved_tokens' "$audit_file")/$MINIMUM_STAGE_TOKENS attempt=$RESUME_ATTEMPT/$MAX_UNDERFILL_RESUMES"
        done < <(find "$OUTPUT_ROOT" -name "stage_audit.json" -type f 2>/dev/null)

        FRESH_TRANSIENT_COUNT=0
        while IFS= read -r usage_file; do
            [ -z "$usage_file" ] && continue
            mtime=$(stat -f %m "$usage_file" 2>/dev/null || stat -c %Y "$usage_file" 2>/dev/null)
            [ "$mtime" -lt "$ATTEMPT_STARTED_EPOCH" ] && continue
            count=$(jq -s '[.[] | select(.status == "forfeited" and .reason == "OpenRouterTransportError")] | length' "$usage_file" 2>/dev/null || echo 0)
            FRESH_TRANSIENT_COUNT=$((FRESH_TRANSIENT_COUNT + count))
        done < <(find "$OUTPUT_ROOT" -name "usage.jsonl" -type f 2>/dev/null)

        if [ "$FRESH_UNDERFILL_COUNT" -eq 0 ] && [ "$FRESH_TRANSIENT_COUNT" -eq 0 ] && \
           [ "$AWAITING_PROVIDER_RECOVERY" -eq 1 ] && [ "$TOKENS_AFTER" -eq "$TOKENS_BEFORE" ]; then
            PROVIDER_RECOVERY_RESUME_COUNT=$((PROVIDER_RECOVERY_RESUME_COUNT + 1))
            if [ "$MAX_PROVIDER_WAITS" -gt 0 ] && [ "$PROVIDER_RECOVERY_RESUME_COUNT" -gt "$MAX_PROVIDER_WAITS" ]; then
                echo "Provider-recovery retry limit reached for $selection after $PROVIDER_RECOVERY_RESUME_COUNT attempts." >&2
                exit 1
            fi
            LIMIT_LABEL="unbounded"; [ "$MAX_PROVIDER_WAITS" -ne 0 ] && LIMIT_LABEL="$MAX_PROVIDER_WAITS"
            echo "PROVIDER_RECOVERY_WAIT selection=$selection charged_tokens=$TOKENS_AFTER attempt=$PROVIDER_RECOVERY_RESUME_COUNT/$LIMIT_LABEL"
            sleep 15
            continue
        fi
        if [ "$FRESH_UNDERFILL_COUNT" -eq 0 ] && [ "$FRESH_TRANSIENT_COUNT" -eq 0 ]; then
            echo "$PHASE failed for $selection for a reason other than a verified underfilled stage or transport failure. Inspect the emitted error before resuming." >&2
            exit 1
        fi
        if [ "$TOKENS_AFTER" -le "$TOKENS_BEFORE" ]; then
            echo "Retryable stage failure made no ledger progress for $selection ($TOKENS_AFTER tokens). Automatic retry stopped to avoid an infinite loop." >&2
            exit 1
        fi
        if [ "$FRESH_TRANSIENT_COUNT" -gt 0 ]; then
            TRANSIENT_RESUME_COUNT=$((TRANSIENT_RESUME_COUNT + 1))
            AWAITING_PROVIDER_RECOVERY=1
            if [ "$TRANSIENT_RESUME_COUNT" -gt "$MAX_TRANSIENT_RESUMES" ]; then
                echo "Transport-resume limit reached for $selection after $TRANSIENT_RESUME_COUNT transient failures." >&2
                exit 1
            fi
            echo "TRANSIENT_RESUME selection=$selection charged_tokens=$TOKENS_AFTER attempt=$TRANSIENT_RESUME_COUNT/$MAX_TRANSIENT_RESUMES"
            continue
        fi
        if [ "$RESUME_ATTEMPT" -ge "$MAX_UNDERFILL_RESUMES" ]; then
            echo "Underfilled-stage resume limit reached for $selection after $RESUME_ATTEMPT attempts." >&2
            exit 1
        fi
    done

    if [ "$PHASE" = "phase1" ]; then
        AUDIT_NAME="phase1_budget_audit.json"
        EXPECTED_LEDGERS="$PHASE1_ENGINE_COUNT"
    else
        AUDIT_NAME="budget_audit.json"
        EXPECTED_LEDGERS=$((PHASE1_ENGINE_COUNT + CONTINUATION_STAGE_COUNT))
    fi
    AUDIT_PATH="$OUTPUT_ROOT/$AUDIT_NAME"
    if [ ! -f "$AUDIT_PATH" ]; then
        echo "Expected audit is missing: $AUDIT_PATH" >&2
        exit 1
    fi
    jq -e '.within_budget == true' "$AUDIT_PATH" > /dev/null || { echo "Budget audit failed for $selection." >&2; exit 1; }
    jq -e '.within_required_token_band == true' "$AUDIT_PATH" > /dev/null || { echo "Stage token-utilization audit failed for $selection." >&2; exit 1; }

    AUDITED_MIN_STAGE=$(jq -r '.minimum_stage_tokens' "$AUDIT_PATH")
    if [ "$AUDITED_MIN_STAGE" -ne "$MINIMUM_STAGE_TOKENS" ]; then
        echo "Unexpected minimum stage-token requirement for $selection: $AUDITED_MIN_STAGE" >&2
        exit 1
    fi
    AUDITED_LEDGERS=$(jq -r '.stage_ledgers' "$AUDIT_PATH")
    if [ "$AUDITED_LEDGERS" -ne "$EXPECTED_LEDGERS" ]; then
        echo "Unexpected ledger count for $selection: $AUDITED_LEDGERS" >&2
        exit 1
    fi
    STAGE_USAGE_COUNT=$(jq -r '.stage_token_usage | length' "$AUDIT_PATH")
    if [ "$STAGE_USAGE_COUNT" -ne "$EXPECTED_LEDGERS" ]; then
        echo "Unexpected per-stage utilization count for $selection: $STAGE_USAGE_COUNT" >&2
        exit 1
    fi
    OUT_OF_BAND=$(jq --argjson lo "$MINIMUM_STAGE_TOKENS" --argjson hi "$STAGE_TOKEN_CAP" \
        '[.stage_token_usage[] | select(.used_or_conservatively_reserved_tokens < $lo or .used_or_conservatively_reserved_tokens > $hi)] | length' \
        "$AUDIT_PATH")
    if [ "$OUT_OF_BAND" -ne 0 ]; then
        echo "Stage outside required token band for $selection; expected $MINIMUM_STAGE_TOKENS-$STAGE_TOKEN_CAP" >&2
        exit 1
    fi

    if [ "$PHASE" = "phase2" ]; then
        PHASE2_STAGE_COUNT=$(jq '[.stage_token_usage[] | select(.path | startswith("stages/phase2/"))] | length' "$AUDIT_PATH")
        if [ "$PHASE2_STAGE_COUNT" -ne 1 ]; then
            echo "Expected exactly one Phase-2 continuation ledger for $selection; found $PHASE2_STAGE_COUNT." >&2
            exit 1
        fi
        FINAL_PROMPT="$OUTPUT_ROOT/omni_4m_outputs/$selection/optimized_omni_prompt_$selection.txt"
        if [ ! -s "$FINAL_PROMPT" ]; then
            echo "Final Omni prompt is missing or empty: $FINAL_PROMPT" >&2
            exit 1
        fi
    fi

    MINIMUM_EXPECTED_TOKENS=$((EXPECTED_LEDGERS * MINIMUM_STAGE_TOKENS))
    AUDITED_TOKENS=$(jq -r '.used_or_conservatively_reserved_tokens' "$AUDIT_PATH")
    TOKEN_CAP=$(jq -r '.token_cap' "$AUDIT_PATH")
    if [ "$AUDITED_TOKENS" -lt "$MINIMUM_EXPECTED_TOKENS" ] || [ "$AUDITED_TOKENS" -gt "$TOKEN_CAP" ]; then
        echo "Aggregate tokens outside the required range for $selection: $AUDITED_TOKENS" >&2
        exit 1
    fi
    AUDITED_USD=$(jq -r '.used_or_conservatively_reserved_usd' "$AUDIT_PATH")
    USD_CAP=$(jq -r '.usd_cap' "$AUDIT_PATH")
    echo "AUDIT_OK $selection tokens=$AUDITED_TOKENS/$TOKEN_CAP usd=$AUDITED_USD/$USD_CAP"
done

if [ "$RUN_ALL" -ne 1 ] && [ "${#SELECTIONS[@]}" -gt 1 ]; then
    echo ""
    echo "Safe default stopped after ${TARGETS[0]}. Inspect its prompts, reports, and audit."
    echo "Pass --run-all only when you want the remaining requested selections to proceed."
fi
