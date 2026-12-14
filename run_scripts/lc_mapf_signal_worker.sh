#!/usr/bin/env bash
set -euo pipefail

MODE="${1:?Usage: bash run_scripts/lc_mapf_signal_worker.sh <validate|train> [poll_interval_seconds]}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the repository root}"

RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results}"
POLL_INTERVAL="${2:-${LC_MAPF_WORKER_POLL_INTERVAL:-60}}"
WORKER_ID="${LC_MAPF_WORKER_ID:-lc-mapf-${MODE}-$$}"
READY_FILE="${LC_MAPF_WORKER_READY_FILE:-}"
LC_MAPF_MANAGED_RUNTIME_ENV_VARS=(
  LC_MAPF_USE_CS_PIBT
  LC_MAPF_VALIDATE_SIZE_START
  LC_MAPF_VALIDATE_SIZE_END
  LC_MAPF_VALIDATE_SIZE_STEP
  LC_MAPF_VALIDATE_NUM_MAP_SEEDS
  LC_MAPF_VALIDATE_NUM_SCENARIO_SEEDS
  LC_MAPF_LACAM_WORKERS
  LC_MAPF_CONNECTIVITY_THRESHOLD
  LC_MAPF_LACAM_SUCCESS_THRESHOLD
  LC_MAPF_GAP_THRESHOLD
  LC_MAPF_FINETUNE_STEPS
  LC_MAPF_EVAL_INTERVAL
  LC_MAPF_CKPT_EVERY_N_EVAL
  LC_MAPF_LEARNING_RATE
  LC_MAPF_MIN_LR
  LC_MAPF_RESET_OPTIMIZER_STATE
  LC_MAPF_KL_WEIGHT
  LC_MAPF_KL_TEMPERATURE
  LC_MAPF_KL_TEACHER_CKPT
  LC_MAPF_KL_MASK_INVALID_TARGETS
  LC_MAPF_FREEZE_POLICY
  LC_MAPF_LORA_ENABLED
  LC_MAPF_LORA_RANK
  LC_MAPF_LORA_ALPHA
  LC_MAPF_LORA_DROPOUT
  LC_MAPF_LORA_TARGET_PRESET
  LC_MAPF_LORA_MERGE_ON_SAVE
  LC_MAPF_TRAIN_BATCH_SIZES
  LC_MAPF_TRAIN_DATA_MODE
  LC_MAPF_ENFORCE_TOTAL_BATCH_SIZE
  LC_MAPF_GT_DATA_PER_FILE
  LC_MAPF_GT_TOTAL_FILES
  LC_MAPF_GT_NUM_AGENTS
  LC_MAPF_GT_WORKERS
  LC_MAPF_GT_MAX_RETRY
  LC_MAPF_DATASET_SAMPLES_PER_FILE
  LC_MAPF_DATASET_WORKERS
  LC_MAPF_BENCHMARK_BASE_PATH
  LC_MAPF_BENCHMARK_FOLDERS
  LC_MAPF_BENCHMARK_DEVICES
  LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE
  LC_MAPF_CHECKPOINT_SELECTION_ENABLED
  LC_MAPF_CHECKPOINT_SELECTION_STRIDE_STEPS
  LC_MAPF_CHECKPOINT_SELECTION_INCLUDE_FINAL
  LC_MAPF_CHECKPOINT_SELECTION_BENCHMARK_ALL
  LC_MAPF_CHECKPOINT_SELECTION_METRIC
  LC_MAPF_CHECKPOINT_SELECTION_MODE
  LC_MAPF_CHECKPOINT_SELECTION_TIMEOUT
  LC_MAPF_TRAIN_BENCHMARK_WAIT_STEP
  LC_MAPF_TRAIN_BENCHMARK_TIMEOUT
  LC_MAPF_RUNTIME_OVERRIDES
  LC_MAPF_LIVE_OVERRIDES
)

case "$MODE" in
  validate)
    SIGNAL_NAME="LC_MAPF_VALIDATE"
    JOB_SCRIPT="$PROJECT_ROOT/run_scripts/lc_mapf_run_validate_job.sh"
    ;;
  train | train_and_benchmark)
    SIGNAL_NAME="TRAIN_AND_BENCHMARK"
    JOB_SCRIPT="$PROJECT_ROOT/run_scripts/lc_mapf_run_train_and_benchmark_job.sh"
    ;;
  *)
    echo "Unknown worker mode '$MODE'. Expected 'validate' or 'train'." >&2
    exit 1
    ;;
esac

if ! [[ "$POLL_INTERVAL" =~ ^[1-9][0-9]*$ ]]; then
  echo "Poll interval must be a positive integer, got '$POLL_INTERVAL'" >&2
  exit 1
fi

echo "LC-MAPF $MODE worker started: worker_id=$WORKER_ID results_dir=$RESULTS_DIR poll_interval=${POLL_INTERVAL}s"
echo "Watching for .$SIGNAL_NAME requests and claiming with atomic mkdir."

if [[ -n "$READY_FILE" ]]; then
  mkdir -p "$(dirname "$READY_FILE")"
  {
    echo "worker_id=$WORKER_ID"
    echo "mode=$MODE"
    echo "signal=$SIGNAL_NAME"
    echo "results_dir=$RESULTS_DIR"
    echo "ready_at=$(date -Iseconds)"
  } > "$READY_FILE.tmp"
  mv "$READY_FILE.tmp" "$READY_FILE"
  echo "Wrote worker readiness file: $READY_FILE"
fi

refresh_active_run_env() {
  local run_env_file run_active_file
  run_env_file="${LC_MAPF_EVOMAPF_RUN_ENV_FILE:-$RESULTS_DIR/.lc_evomapf_env}"
  run_active_file="${LC_MAPF_EVOMAPF_RUN_ACTIVE_FILE:-$RESULTS_DIR/.lc_evomapf_active}"
  if [[ -f "$run_active_file" && -f "$run_env_file" ]]; then
    local name
    for name in "${LC_MAPF_MANAGED_RUNTIME_ENV_VARS[@]}"; do
      unset "$name"
    done
    source "$run_env_file"
    export LC_MAPF_USE_CS_PIBT="${LC_MAPF_USE_CS_PIBT:-0}"
    echo "Loaded active run env for CODE_ID job: LC_MAPF_USE_CS_PIBT=$LC_MAPF_USE_CS_PIBT LC_MAPF_FREEZE_POLICY=${LC_MAPF_FREEZE_POLICY:-unset} LC_MAPF_RESET_OPTIMIZER_STATE=${LC_MAPF_RESET_OPTIMIZER_STATE:-unset} LC_MAPF_KL_WEIGHT=${LC_MAPF_KL_WEIGHT:-unset} LC_MAPF_LORA_ENABLED=${LC_MAPF_LORA_ENABLED:-unset} LC_MAPF_CHECKPOINT_SELECTION_ENABLED=${LC_MAPF_CHECKPOINT_SELECTION_ENABLED:-unset}"
  fi
}

pending_dirs_sorted() {
  local dir code_id sort_key
  for dir in "$RESULTS_DIR"/*; do
    [ -d "$dir/signals" ] || continue

    if [[ -f "$dir/signals/.$SIGNAL_NAME" \
          && ! -f "$dir/signals/.${SIGNAL_NAME}_END" \
          && ! -f "$dir/signals/.${SIGNAL_NAME}_START" \
          && ! -d "$dir/signals/.${SIGNAL_NAME}_CLAIM" ]]; then
      code_id="$(basename "$dir")"
      sort_key="${code_id#*-}"
      printf "%s\t%s\n" "$sort_key" "$dir"
    fi
  done | sort -k1,1 | cut -f2-
}

try_claim_and_run() {
  local dir="$1"
  local code_id signals_dir claim_dir start_flag
  code_id="$(basename "$dir")"
  signals_dir="$dir/signals"
  claim_dir="$signals_dir/.${SIGNAL_NAME}_CLAIM"
  start_flag="$signals_dir/.${SIGNAL_NAME}_START"

  if ! mkdir "$claim_dir" 2>/dev/null; then
    return 1
  fi

  {
    echo "worker_id=$WORKER_ID"
    echo "mode=$MODE"
    echo "code_id=$code_id"
    echo "claimed_at=$(date -Iseconds)"
  } > "$claim_dir/owner"

  printf "%s\nworker_id=%s\n" "$(date -Iseconds)" "$WORKER_ID" > "$start_flag"
  echo "Claimed CODE_ID='$code_id' for $SIGNAL_NAME"
  refresh_active_run_env

  if bash "$JOB_SCRIPT" "$code_id"; then
    echo "Finished CODE_ID='$code_id' for $SIGNAL_NAME"
  else
    echo "Job script failed for CODE_ID='$code_id' and wrote the error flag if possible." >&2
  fi
  return 0
}

while true; do
  did_work=0

  while IFS= read -r dir; do
    [ -n "$dir" ] || continue
    if try_claim_and_run "$dir"; then
      did_work=1
      break
    fi
  done < <(pending_dirs_sorted)

  if (( did_work == 0 )); then
    echo "No unclaimed .$SIGNAL_NAME requests at $(date -Iseconds)"
  fi

  sleep "$POLL_INTERVAL"
done
