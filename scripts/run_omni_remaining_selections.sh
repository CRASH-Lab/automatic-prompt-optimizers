#!/usr/bin/env bash
# Finish the in-progress 4M-total Omni campaign, one selection at a time.
#
# For each selection this runs Phase-1 -> GREEN/ROUGE composite rerank ->
# Phase-2 sequentially, and only moves on to the next selection once all
# three stages for the current one have finished. Every stage is checkpointed
# by radiology_omni itself, so re-running this script after a failure or an
# interruption resumes instead of repeating paid work.
#
# Usage:
#   scripts/run_omni_remaining_selections.sh [SELECTION ...]
#
# With no arguments it processes, in order: CTH_R4 CXR_R1 CXR_R2 CXR_R3 CXR_R4
# (the five selections not yet fully completed in the Novita 4M-total run).

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ ! -f .env ]]; then
  echo "ERROR: .env not found at $REPO_ROOT/.env (need OPENROUTER_API_KEY, GREEN_URL, GREEN_API_TOKEN)" >&2
  exit 1
fi
set -a
# shellcheck disable=SC1091
source .env
set +a

: "${OPENROUTER_API_KEY:?OPENROUTER_API_KEY missing from .env}"
: "${GREEN_URL:?GREEN_URL missing from .env}"
: "${GREEN_API_TOKEN:?GREEN_API_TOKEN missing from .env}"

PYTHON="$REPO_ROOT/.venv-omni-test/bin/python3"
if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: $PYTHON not found. Expected the existing .venv-omni-test environment." >&2
  exit 1
fi

CONFIG="$REPO_ROOT/configs/omni_radiology_deepseek_v4pro_novita_4m_total_20260910.json"
# Each selection gets its own dedicated output-root nested under BASE_ROOT
# (BASE_ROOT/<SELECTION>): rerank_phase1_composite.py's --phase1-base looks
# for <phase1-base>/<selection>/run_manifest.json, so Phase-1, rerank, and
# Phase-2 for a given selection must all point at that same per-selection
# directory, with BASE_ROOT passed as --phase1-base.
BASE_ROOT="$REPO_ROOT/results/omni_4m_total_remaining_selections_novita_20260912"
DATASET_ROOT="$REPO_ROOT/dataset_jsonl"
LOG_DIR="${BASE_ROOT}.resume_logs"
mkdir -p "$LOG_DIR"

if [[ "$#" -gt 0 ]]; then
  SELECTIONS=("$@")
else
  SELECTIONS=(CTH_R4 CXR_R1 CXR_R2 CXR_R3 CXR_R4)
fi

log_section() {
  echo
  echo "============================================================"
  echo "$(date -u +%FT%TZ)  $1"
  echo "============================================================"
}

# Growing-context engines (AutoResearch, Meta-Harness) can hit the stage's
# minimum-token-utilization floor without reaching it in one pass: once
# remaining stage budget drops below one proposal call's worst-case size,
# radiology_omni's ledger refuses that call outright (RuntimeError), even
# though a smaller call could still slip through and nudge the stage forward.
# Resuming re-attaches to the same persistent conversation rather than
# restarting, so retrying is the accepted way to make incremental progress
# here rather than a sign the attempt is broken.
PHASE1_MAX_ATTEMPTS=40
PHASE1_RETRY_SLEEP_SECONDS=5

run_phase1() {
  local sel="$1"
  local sel_root="$BASE_ROOT/$sel"
  local attempt attempt_log
  for ((attempt = 1; attempt <= PHASE1_MAX_ATTEMPTS; attempt++)); do
    echo "phase1 attempt ${attempt}/${PHASE1_MAX_ATTEMPTS} for ${sel}"
    attempt_log="$(mktemp)"
    if "$PYTHON" -c "from radiology_omni.cli import main; import sys; sys.exit(main())" \
      phase1 \
      --workspace-root "$REPO_ROOT" \
      --dataset-root "$DATASET_ROOT" \
      --output-root "$sel_root" \
      --config "$CONFIG" \
      --selections "$sel" \
      --confirm-paid-run 2>&1 | tee "$attempt_log"; then
      rm -f "$attempt_log"
      return 0
    fi
    # A run-identity mismatch means the output-root's checkpoints were made
    # under different code/config/data than what's on disk now (e.g. a
    # radiology_omni source edit). Retrying identically can never fix this --
    # it needs a fresh output-root -- so fail fast instead of burning through
    # every attempt with a misleading token-utilization message.
    if grep -q "Run identity mismatch" "$attempt_log"; then
      echo "ERROR: phase1 for ${sel} hit a run-identity mismatch: ${sel_root} was built under different code/config/data than what's on disk now. Remove ${sel_root} and re-run to start it fresh under the current code." >&2
      rm -f "$attempt_log"
      return 1
    fi
    rm -f "$attempt_log"
    echo "phase1 attempt ${attempt} failed for ${sel}; retrying in ${PHASE1_RETRY_SLEEP_SECONDS}s..."
    sleep "$PHASE1_RETRY_SLEEP_SECONDS"
  done
  echo "ERROR: phase1 for ${sel} did not clear the minimum token utilization floor after ${PHASE1_MAX_ATTEMPTS} attempts." >&2
  return 1
}

run_rerank() {
  local sel="$1"
  local sel_root="$BASE_ROOT/$sel"
  "$PYTHON" "$REPO_ROOT/scripts/rerank_phase1_composite.py" \
    --workspace-root "$REPO_ROOT" \
    --dataset-root "$DATASET_ROOT" \
    --phase1-base "$BASE_ROOT" \
    --output-root "$sel_root" \
    --config "$CONFIG" \
    --green-url "$GREEN_URL" \
    --green-api-style batch \
    --selections "$sel" \
    --confirm-paid-run
}

# rerank_phase1_composite.py stages its decision for a Colab handoff at
# <output-root>/phase2_handoff/<selection>/composite_decisions/<selection>.json
# rather than writing it where radiology_omni.runner.run_phase2 actually reads
# it from (<output-root>/composite_decisions/<selection>.json). Copy it into
# place locally instead of doing that handoff by hand.
stage_composite_decision() {
  local sel="$1"
  local sel_root="$BASE_ROOT/$sel"
  local staged="$sel_root/phase2_handoff/$sel/composite_decisions/$sel.json"
  if [[ ! -f "$staged" ]]; then
    echo "ERROR: expected staged composite decision not found: $staged" >&2
    return 1
  fi
  mkdir -p "$sel_root/composite_decisions"
  cp "$staged" "$sel_root/composite_decisions/$sel.json"
}

# Phase-2's fresh continuation stage is subject to the exact same
# minimum-token-utilization floor as Phase-1, so it needs the same retry
# treatment (see the comment above run_phase1).
run_phase2() {
  local sel="$1"
  local sel_root="$BASE_ROOT/$sel"
  local attempt attempt_log
  stage_composite_decision "$sel"
  for ((attempt = 1; attempt <= PHASE1_MAX_ATTEMPTS; attempt++)); do
    echo "phase2 attempt ${attempt}/${PHASE1_MAX_ATTEMPTS} for ${sel}"
    attempt_log="$(mktemp)"
    if "$PYTHON" "$REPO_ROOT/scripts/run_omni_phase2_selection.py" \
      --workspace-root "$REPO_ROOT" \
      --dataset-root "$DATASET_ROOT" \
      --output-root "$sel_root" \
      --config "$CONFIG" \
      --selection "$sel" \
      --confirm-paid-run 2>&1 | tee "$attempt_log"; then
      rm -f "$attempt_log"
      return 0
    fi
    if grep -q "Run identity mismatch" "$attempt_log"; then
      echo "ERROR: phase2 for ${sel} hit a run-identity mismatch: ${sel_root} was built under different code/config/data than what's on disk now. Remove ${sel_root} and re-run to start it fresh under the current code." >&2
      rm -f "$attempt_log"
      return 1
    fi
    rm -f "$attempt_log"
    echo "phase2 attempt ${attempt} failed for ${sel}; retrying in ${PHASE1_RETRY_SLEEP_SECONDS}s..."
    sleep "$PHASE1_RETRY_SLEEP_SECONDS"
  done
  echo "ERROR: phase2 for ${sel} did not clear the minimum token utilization floor after ${PHASE1_MAX_ATTEMPTS} attempts." >&2
  return 1
}

for sel in "${SELECTIONS[@]}"; do
  log="$LOG_DIR/${sel}_$(date -u +%Y%m%dT%H%M%SZ).log"
  log_section "START $sel" | tee -a "$log"

  echo "-- phase1 $sel --" | tee -a "$log"
  run_phase1 "$sel" 2>&1 | tee -a "$log"

  echo "-- rerank $sel --" | tee -a "$log"
  run_rerank "$sel" 2>&1 | tee -a "$log"

  echo "-- phase2 $sel --" | tee -a "$log"
  run_phase2 "$sel" 2>&1 | tee -a "$log"

  log_section "DONE $sel" | tee -a "$log"
done

echo
echo "ALL REQUESTED SELECTIONS COMPLETE: ${SELECTIONS[*]}"
