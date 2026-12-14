#!/usr/bin/env bash
set -euo pipefail

CODE_ID="${1:?Usage: bash run_scripts/lc_mapf_run_validate_job.sh <code_id>}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the repository root}"

RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results}"
SIGNALS_DIR="$RESULTS_DIR/$CODE_ID/signals"
END_FLAG="$SIGNALS_DIR/.LC_MAPF_VALIDATE_END"
ERROR_FLAG="$SIGNALS_DIR/.LC_MAPF_VALIDATE_ERROR"

mkdir -p "$SIGNALS_DIR"

START_TIME="$(date +%s)"

write_duration_flag() {
  local target="$1"
  local end_time dur human
  end_time="$(date +%s)"
  dur=$((end_time - START_TIME))
  human="$((dur / 3600))h $(((dur % 3600) / 60))m $((dur % 60))s"
  printf "%s\nDuration: %s\n" "$(date -Iseconds)" "$human" > "$target"
  echo "Created: $target"
}

on_exit() {
  local status=$?
  if (( status != 0 )); then
    {
      date -Iseconds
      echo "Exit code: $status"
      echo "LC-MAPF validation failed for CODE_ID=$CODE_ID"
    } > "$ERROR_FLAG"
    echo "Created: $ERROR_FLAG" >&2
  fi
  exit "$status"
}
trap on_exit EXIT

cd "$PROJECT_ROOT"
runtime_exports="$(uv run python run_scripts/lc_mapf_runtime_env.py)"
eval "$runtime_exports"

cd "$PROJECT_ROOT/LC-MAPF"

uv run evaluate_custom_maps.py \
  --code_id="$CODE_ID" \
  --source_dir="$RESULTS_DIR" \
  --eval_root="$RESULTS_DIR/$CODE_ID/validate_results" \
  --size_start="$LC_MAPF_VALIDATE_SIZE_START" \
  --size_end="$LC_MAPF_VALIDATE_SIZE_END" \
  --size_step="$LC_MAPF_VALIDATE_SIZE_STEP" \
  --num_map_seeds="$LC_MAPF_VALIDATE_NUM_MAP_SEEDS" \
  --num_scenario_seeds="$LC_MAPF_VALIDATE_NUM_SCENARIO_SEEDS" \
  --prefix="lc_mapf" \
  --weights_path="$RESULTS_DIR/best_results/best_checkpoint.pt" \
  --use_cs_pibt="$LC_MAPF_USE_CS_PIBT"

write_duration_flag "$END_FLAG"
