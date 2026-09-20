#!/usr/bin/env bash
# Bundle everything needed to run the Phase-1 GREEN/ROUGE rerank on a
# separate machine (e.g. a Colab GPU runtime): the rerank script, its
# notebook, the pinned config, the source dataset, and the Phase-1
# candidates/audits for all 8 selections.
#
# Bash port of the original build_phase1_rerank_bundle.ps1.
#
# Requires: zip, unzip, shasum (or sha256sum), python3.
#
# Usage:
#   ./scripts/build_phase1_rerank_bundle.sh \
#       --phase1-base omni_4m_total_campaign \
#       --destination omni-phase1-green-rouge-vote-a100-4m-total.zip

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/.." && pwd)"
PHASE1_BASE="omni_4m_total_campaign"
DESTINATION="omni-phase1-green-rouge-vote-a100-4m-total.zip"

usage() {
    cat <<'EOF'
Usage: build_phase1_rerank_bundle.sh [options]

  --workspace-root PATH   Default: this repo's root
  --phase1-base PATH      Default: omni_4m_total_campaign
  --destination PATH      Default: omni-phase1-green-rouge-vote-a100-4m-total.zip
  -h, --help              Show this help.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --workspace-root) WORKSPACE="$2"; shift 2 ;;
        --phase1-base) PHASE1_BASE="$2"; shift 2 ;;
        --destination) DESTINATION="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

case "$PHASE1_BASE" in
    /*) PHASE1="$PHASE1_BASE" ;;
    *) PHASE1="$WORKSPACE/$PHASE1_BASE" ;;
esac
if [ ! -d "$PHASE1" ]; then
    echo "Phase-1 base directory not found: $PHASE1" >&2
    exit 1
fi
PHASE1="$(cd "$PHASE1" && pwd)"

case "$DESTINATION" in
    /*) DESTINATION_PATH="$DESTINATION" ;;
    *) DESTINATION_PATH="$WORKSPACE/$DESTINATION" ;;
esac
mkdir -p "$(dirname "$DESTINATION_PATH")"

SELECTIONS=(CTH_R1 CTH_R2 CTH_R3 CTH_R4 CXR_R1 CXR_R2 CXR_R3 CXR_R4)
TEMPORARY="$(mktemp -d "${TMPDIR:-/tmp}/omni-rerank-bundle-XXXXXXXX")"
BUNDLE="$TEMPORARY/bundle"
mkdir -p "$BUNDLE"

cleanup() {
    case "$TEMPORARY" in
        "${TMPDIR:-/tmp}"/omni-rerank-bundle-*) rm -rf "$TEMPORARY" ;;
    esac
}
trap cleanup EXIT

copy_bundle_file() {
    local source="$1" relative_destination="$2"
    if [ ! -f "$source" ]; then
        echo "Required file is missing from the workspace: $source" >&2
        exit 1
    fi
    local target="$BUNDLE/$relative_destination"
    mkdir -p "$(dirname "$target")"
    cp "$source" "$target"
}

# NOTE: the notebook and doc live under notebooks/omni/ and docs/omni/ in
# this repo's layout (the original PowerShell script expected them at the
# workspace root, from an earlier layout).
for relative in \
    "pyproject.toml" \
    "requirements-omni-colab.txt" \
    "notebooks/omni/Omni_Phase1_GREEN_ROUGE_Rerank_A100.ipynb" \
    "docs/omni/OMNI_PHASE1_GREEN_ROUGE_RERANK.md" \
    "scripts/rerank_phase1_composite.py" \
    "configs/omni_radiology_deepseek_v4pro_4m_total.json"
do
    copy_bundle_file "$WORKSPACE/$relative" "$relative"
done

PACKAGE_ROOT="$WORKSPACE/radiology_omni"
while IFS= read -r file; do
    relative="${file#"$WORKSPACE"/}"
    copy_bundle_file "$file" "$relative"
done < <(find "$PACKAGE_ROOT" -name "*.py" -type f)

DATASET_ROOT="$WORKSPACE/dataset_jsonl"
TRAINING_FILES=()
while IFS= read -r file; do
    TRAINING_FILES+=("$file")
done < <(find "$DATASET_ROOT" -name "*_train.jsonl" -type f)
if [ "${#TRAINING_FILES[@]}" -ne 8 ]; then
    echo "Expected exactly eight training JSONLs; found ${#TRAINING_FILES[@]}." >&2
    exit 1
fi
for file in "${TRAINING_FILES[@]}"; do
    relative="${file#"$WORKSPACE"/}"
    copy_bundle_file "$file" "$relative"
done

for selection in "${SELECTIONS[@]}"; do
    selection_root="$PHASE1/$selection"
    for relative in \
        "run_manifest.json" \
        "phase1_budget_audit.json" \
        "phase1_summary.json" \
        "phase1_audits/$selection.json" \
        "phase1_candidates/$selection/candidate_registry.json" \
        "phase1_candidates/$selection/optimized_gepa_prompt_$selection.txt" \
        "phase1_candidates/$selection/optimized_autoresearch_prompt_$selection.txt" \
        "phase1_candidates/$selection/optimized_meta_harness_prompt_$selection.txt"
    do
        copy_bundle_file "$selection_root/$relative" "phase1_campaign/$selection/$relative"
    done
done

sha256_of() {
    if command -v shasum > /dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}

# Built outside $BUNDLE first: writing straight into $BUNDLE would create
# bundle_manifest.json before this loop's `find` runs (redirection opens the
# file up front), making the manifest self-referencing with a bogus
# in-progress size/hash for itself.
MANIFEST_STAGING="$TEMPORARY/bundle_manifest.json"
{
    echo '{'
    echo '  "schema_version": 1,'
    echo '  "purpose": "Omni Phase-1 fresh matched GREEN/ROUGE optimize_vote",'
    echo '  "secret_files_included": false,'
    selections_json=""
    for s in "${SELECTIONS[@]}"; do
        [ -n "$selections_json" ] && selections_json="$selections_json,"
        selections_json="$selections_json\"$s\""
    done
    printf '  "selections": [%s],\n' "$selections_json"
    file_count=$(find "$BUNDLE" -type f | wc -l | tr -d ' ')
    echo "  \"file_count_before_manifest\": $file_count,"
    echo '  "files": ['
    first=1
    while IFS= read -r file; do
        relative="${file#"$BUNDLE"/}"
        bytes=$(wc -c < "$file" | tr -d ' ')
        sha=$(sha256_of "$file")
        [ "$first" -eq 0 ] && echo ','
        first=0
        printf '    {"path": "%s", "bytes": %s, "sha256": "%s"}' "$relative" "$bytes" "$sha"
    done < <(find "$BUNDLE" -type f | sort)
    echo ''
    echo '  ]'
    echo '}'
} > "$MANIFEST_STAGING"
MANIFEST_PATH="$BUNDLE/bundle_manifest.json"
mv "$MANIFEST_STAGING" "$MANIFEST_PATH"

rm -f "$DESTINATION_PATH"
(cd "$BUNDLE" && zip -q -r -X "$DESTINATION_PATH" .)

REQUIRED_ENTRIES=(
    "bundle_manifest.json"
    "scripts/rerank_phase1_composite.py"
    "notebooks/omni/Omni_Phase1_GREEN_ROUGE_Rerank_A100.ipynb"
)
ZIP_ENTRIES="$(unzip -Z1 "$DESTINATION_PATH")"
for required in "${REQUIRED_ENTRIES[@]}"; do
    if ! grep -qxF "$required" <<< "$ZIP_ENTRIES"; then
        echo "Built archive is missing required entry: $required" >&2
        exit 1
    fi
done

ZIP_BYTES=$(wc -c < "$DESTINATION_PATH" | tr -d ' ')
ZIP_SHA=$(sha256_of "$DESTINATION_PATH")
echo "BUNDLE_READY $DESTINATION_PATH"
echo "BYTES $ZIP_BYTES"
echo "SHA256 $ZIP_SHA"
