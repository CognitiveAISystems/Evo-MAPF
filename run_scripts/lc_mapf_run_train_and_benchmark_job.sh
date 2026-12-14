#!/usr/bin/env bash
set -euo pipefail

CODE_ID="${1:?Usage: bash run_scripts/lc_mapf_run_train_and_benchmark_job.sh <code_id>}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the repository root}"

RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results}"
SIGNALS_DIR="$RESULTS_DIR/$CODE_ID/signals"
END_FLAG="$SIGNALS_DIR/.TRAIN_AND_BENCHMARK_END"
ERROR_FLAG="$SIGNALS_DIR/.TRAIN_AND_BENCHMARK_ERROR"
TRAIN_GPUS="${LC_MAPF_TRAIN_GPUS:-1}"
BASELINE_LOCK_DIR="$RESULTS_DIR/.baseline_benchmark_lock"
BASELINE_CONTEXT_FILE="$RESULTS_DIR/best_results/lc_mapf_benchmark_context.env"
BASELINE_LOCK_HELD=0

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

release_baseline_lock() {
  if (( BASELINE_LOCK_HELD )); then
    rm -f "$BASELINE_LOCK_DIR/owner"
    rmdir "$BASELINE_LOCK_DIR" 2>/dev/null || true
    BASELINE_LOCK_HELD=0
  fi
}

on_exit() {
  local status=$?
  release_baseline_lock
  if (( status != 0 )); then
    {
      date -Iseconds
      echo "Exit code: $status"
      echo "LC-MAPF train-and-benchmark failed for CODE_ID=$CODE_ID"
    } > "$ERROR_FLAG"
    echo "Created: $ERROR_FLAG" >&2
  fi
  exit "$status"
}
trap on_exit EXIT

cd "$PROJECT_ROOT"
runtime_exports="$(uv run python run_scripts/lc_mapf_runtime_env.py)"
eval "$runtime_exports"

if ! [[ "$TRAIN_GPUS" =~ ^[1-9][0-9]*$ ]]; then
  echo "LC_MAPF_TRAIN_GPUS must be a positive integer, got '$TRAIN_GPUS'" >&2
  exit 1
fi

normalize_runtime_bool() {
  local value="$1"
  local name="$2"
  case "${value,,}" in
    1|true|yes|on) echo "1" ;;
    0|false|no|off) echo "0" ;;
    *) echo "$name must be a boolean-like value, got '$value'" >&2; exit 1 ;;
  esac
}

LC_MAPF_LORA_ENABLED="$(normalize_runtime_bool "${LC_MAPF_LORA_ENABLED:-0}" LC_MAPF_LORA_ENABLED)"
LC_MAPF_LORA_MERGE_ON_SAVE="$(normalize_runtime_bool "${LC_MAPF_LORA_MERGE_ON_SAVE:-1}" LC_MAPF_LORA_MERGE_ON_SAVE)"
LC_MAPF_CHECKPOINT_SELECTION_ENABLED="$(normalize_runtime_bool "${LC_MAPF_CHECKPOINT_SELECTION_ENABLED:-0}" LC_MAPF_CHECKPOINT_SELECTION_ENABLED)"
LC_MAPF_CHECKPOINT_SELECTION_INCLUDE_FINAL="$(normalize_runtime_bool "${LC_MAPF_CHECKPOINT_SELECTION_INCLUDE_FINAL:-1}" LC_MAPF_CHECKPOINT_SELECTION_INCLUDE_FINAL)"
LC_MAPF_CHECKPOINT_SELECTION_BENCHMARK_ALL="$(normalize_runtime_bool "${LC_MAPF_CHECKPOINT_SELECTION_BENCHMARK_ALL:-0}" LC_MAPF_CHECKPOINT_SELECTION_BENCHMARK_ALL)"
LC_MAPF_CHECKPOINT_SELECTION_STRIDE_STEPS="${LC_MAPF_CHECKPOINT_SELECTION_STRIDE_STEPS:-2000}"
LC_MAPF_CHECKPOINT_SELECTION_METRIC="${LC_MAPF_CHECKPOINT_SELECTION_METRIC:-avg_soc}"
LC_MAPF_CHECKPOINT_SELECTION_MODE="${LC_MAPF_CHECKPOINT_SELECTION_MODE:-min}"
LC_MAPF_CHECKPOINT_SELECTION_TIMEOUT="${LC_MAPF_CHECKPOINT_SELECTION_TIMEOUT:-7200}"
if ! [[ "$LC_MAPF_CHECKPOINT_SELECTION_STRIDE_STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "LC_MAPF_CHECKPOINT_SELECTION_STRIDE_STEPS must be a positive integer, got '$LC_MAPF_CHECKPOINT_SELECTION_STRIDE_STEPS'" >&2
  exit 1
fi
if ! [[ "$LC_MAPF_CHECKPOINT_SELECTION_TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
  echo "LC_MAPF_CHECKPOINT_SELECTION_TIMEOUT must be a positive integer, got '$LC_MAPF_CHECKPOINT_SELECTION_TIMEOUT'" >&2
  exit 1
fi
case "$LC_MAPF_CHECKPOINT_SELECTION_METRIC" in
  avg_soc) ;;
  *) echo "LC_MAPF_CHECKPOINT_SELECTION_METRIC must be avg_soc, got '$LC_MAPF_CHECKPOINT_SELECTION_METRIC'" >&2; exit 1 ;;
esac
case "$LC_MAPF_CHECKPOINT_SELECTION_MODE" in
  min|max) ;;
  *) echo "LC_MAPF_CHECKPOINT_SELECTION_MODE must be min or max, got '$LC_MAPF_CHECKPOINT_SELECTION_MODE'" >&2; exit 1 ;;
esac
LC_MAPF_BENCHMARK_DEVICES="${LC_MAPF_BENCHMARK_DEVICES-auto}"
LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE="${LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE:-1}"
if ! [[ "$LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE" =~ ^[1-9][0-9]*$ ]]; then
  echo "LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE must be a positive integer, got '$LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE'" >&2
  exit 1
fi
LC_MAPF_BENCHMARK_DEVICE_ARGS=()
if [[ -n "$LC_MAPF_BENCHMARK_DEVICES" && "${LC_MAPF_BENCHMARK_DEVICES,,}" != "legacy" ]]; then
  LC_MAPF_BENCHMARK_DEVICE_ARGS=(--devices="$LC_MAPF_BENCHMARK_DEVICES")
fi

if ! [[ "${LC_MAPF_LORA_RANK:-4}" =~ ^[1-9][0-9]*$ ]]; then
  echo "LC_MAPF_LORA_RANK must be a positive integer, got '${LC_MAPF_LORA_RANK:-}'" >&2
  exit 1
fi
case "${LC_MAPF_LORA_TARGET_PRESET:-decoder_action}" in
  decoder_action|all_transformer|heads_only) ;;
  *) echo "LC_MAPF_LORA_TARGET_PRESET must be decoder_action, all_transformer, or heads_only; got '${LC_MAPF_LORA_TARGET_PRESET:-}'" >&2; exit 1 ;;
esac

cd "$PROJECT_ROOT/LC-MAPF"

baseline_context_is_valid() {
  if [[ ! -f "$BASELINE_CONTEXT_FILE" ]]; then
    if [[ "$LC_MAPF_USE_CS_PIBT" == "1" ]]; then
      echo "Baseline benchmark context is missing; accepting legacy shielded baseline."
      return 0
    fi
    echo "Missing baseline benchmark context for LC_MAPF_USE_CS_PIBT=$LC_MAPF_USE_CS_PIBT: $BASELINE_CONTEXT_FILE"
    return 1
  fi
  if ! grep -Fxq "LC_MAPF_USE_CS_PIBT=$LC_MAPF_USE_CS_PIBT" "$BASELINE_CONTEXT_FILE"; then
    echo "Baseline benchmark shielding mode does not match LC_MAPF_USE_CS_PIBT=$LC_MAPF_USE_CS_PIBT: $BASELINE_CONTEXT_FILE"
    return 1
  fi
  if ! grep -Fxq "LC_MAPF_BENCHMARK_BASE_PATH=$LC_MAPF_BENCHMARK_BASE_PATH" "$BASELINE_CONTEXT_FILE"; then
    echo "Baseline benchmark base path does not match LC_MAPF_BENCHMARK_BASE_PATH=$LC_MAPF_BENCHMARK_BASE_PATH: $BASELINE_CONTEXT_FILE"
    return 1
  fi
  if ! grep -Fxq "LC_MAPF_BENCHMARK_FOLDERS=$LC_MAPF_BENCHMARK_FOLDERS" "$BASELINE_CONTEXT_FILE"; then
    echo "Baseline benchmark folders do not match LC_MAPF_BENCHMARK_FOLDERS=$LC_MAPF_BENCHMARK_FOLDERS: $BASELINE_CONTEXT_FILE"
    return 1
  fi
  if ! grep -Fxq "LC_MAPF_BENCHMARK_DEVICES=$LC_MAPF_BENCHMARK_DEVICES" "$BASELINE_CONTEXT_FILE"; then
    echo "Baseline benchmark devices do not match LC_MAPF_BENCHMARK_DEVICES=$LC_MAPF_BENCHMARK_DEVICES: $BASELINE_CONTEXT_FILE"
    return 1
  fi
  if ! grep -Fxq "LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE=$LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE" "$BASELINE_CONTEXT_FILE"; then
    echo "Baseline benchmark workers per device do not match LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE=$LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE: $BASELINE_CONTEXT_FILE"
    return 1
  fi
  return 0
}

write_baseline_context() {
  mkdir -p "$(dirname "$BASELINE_CONTEXT_FILE")"
  {
    echo "LC_MAPF_USE_CS_PIBT=$LC_MAPF_USE_CS_PIBT"
    echo "LC_MAPF_BENCHMARK_BASE_PATH=$LC_MAPF_BENCHMARK_BASE_PATH"
    echo "LC_MAPF_BENCHMARK_FOLDERS=$LC_MAPF_BENCHMARK_FOLDERS"
    echo "LC_MAPF_BENCHMARK_DEVICES=$LC_MAPF_BENCHMARK_DEVICES"
    echo "LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE=$LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE"
  } > "$BASELINE_CONTEXT_FILE"
}

baseline_is_valid() {
  local benchmark_json folder
  if ! baseline_context_is_valid; then
    return 1
  fi
  IFS=',' read -r -a BENCHMARK_FOLDERS <<< "$LC_MAPF_BENCHMARK_FOLDERS"
  for folder in "${BENCHMARK_FOLDERS[@]}"; do
    folder="${folder//[[:space:]]/}"
    if [[ -z "$folder" ]]; then
      continue
    fi
    benchmark_json="$RESULTS_DIR/best_results/$folder/LC-MAPF.json"
    if [[ ! -f "$benchmark_json" ]]; then
      echo "Missing baseline benchmark JSON: $benchmark_json"
      return 1
    fi
    if ! uv run python "$PROJECT_ROOT/run_scripts/lc_mapf_validate_benchmark_json.py" "$benchmark_json"; then
      echo "Invalid baseline benchmark JSON: $benchmark_json"
      return 1
    fi
  done
  return 0
}

acquire_baseline_lock() {
  local now owner_file start_time wait_seconds timeout_seconds
  wait_seconds="${LC_MAPF_BASELINE_LOCK_WAIT_SECONDS:-30}"
  timeout_seconds="${LC_MAPF_BASELINE_LOCK_TIMEOUT_SECONDS:-21600}"
  start_time="$(date +%s)"

  while ! mkdir "$BASELINE_LOCK_DIR" 2>/dev/null; do
    now="$(date +%s)"
    if (( now - start_time >= timeout_seconds )); then
      echo "Timed out waiting for baseline benchmark lock: $BASELINE_LOCK_DIR" >&2
      if [[ -f "$BASELINE_LOCK_DIR/owner" ]]; then
        echo "Current baseline lock owner:" >&2
        cat "$BASELINE_LOCK_DIR/owner" >&2 || true
      fi
      exit 1
    fi
    echo "Waiting for baseline benchmark lock: $BASELINE_LOCK_DIR"
    sleep "$wait_seconds"
  done

  BASELINE_LOCK_HELD=1
  owner_file="$BASELINE_LOCK_DIR/owner"
  {
    date -Iseconds
    echo "CODE_ID=$CODE_ID"
    echo "PID=$$"
    echo "LC_MAPF_BENCHMARK_FOLDERS=$LC_MAPF_BENCHMARK_FOLDERS"
  } > "$owner_file"
}

ensure_baseline_benchmarks() {
  if baseline_is_valid; then
    echo "Baseline benchmark JSONs are valid for folders: $LC_MAPF_BENCHMARK_FOLDERS"
    return 0
  fi

  acquire_baseline_lock
  if baseline_is_valid; then
    echo "Baseline benchmark JSONs were repaired by another worker: $LC_MAPF_BENCHMARK_FOLDERS"
    release_baseline_lock
    return 0
  fi

  echo "Benchmarking best checkpoint for missing or invalid baseline folders: $LC_MAPF_BENCHMARK_FOLDERS"
  uv run benchmark.py \
    --base_path="$LC_MAPF_BENCHMARK_BASE_PATH" \
    --folders="$LC_MAPF_BENCHMARK_FOLDERS" \
    --weights_path="$RESULTS_DIR/best_results/best_checkpoint.pt" \
    --eval_root="$RESULTS_DIR/best_results" \
    --eval_name='' \
    --save_animations=False \
    --use_cs_pibt="$LC_MAPF_USE_CS_PIBT" \
    "${LC_MAPF_BENCHMARK_DEVICE_ARGS[@]}" \
    --workers_per_device="$LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE"

  write_baseline_context

  if ! baseline_is_valid; then
    echo "Baseline benchmark JSONs are still missing or invalid after repair: $LC_MAPF_BENCHMARK_FOLDERS" >&2
    exit 1
  fi
  echo "Baseline benchmark JSONs are valid after repair: $LC_MAPF_BENCHMARK_FOLDERS"
  release_baseline_lock
}

: "${LC_MAPF_BASE_DATA_MAZES:?Set LC_MAPF_BASE_DATA_MAZES to the generated maze replay corpus}"
: "${LC_MAPF_BASE_DATA_HOUSE:?Set LC_MAPF_BASE_DATA_HOUSE to the generated house replay corpus}"
: "${LC_MAPF_BASE_DATA_RANDOM:?Set LC_MAPF_BASE_DATA_RANDOM to the generated random-map replay corpus}"

for base_data_dir in "$LC_MAPF_BASE_DATA_MAZES" "$LC_MAPF_BASE_DATA_HOUSE" "$LC_MAPF_BASE_DATA_RANDOM"; do
  if [[ ! -d "$base_data_dir" ]]; then
    echo "Required base replay corpus is missing: $base_data_dir" >&2
    exit 1
  fi
done

python_list_literal() {
  uv run python -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@"
}

case "${LC_MAPF_TRAIN_DATA_MODE:-base_candidate_best}" in
  base_candidate_best)
    TRAIN_DATA_FILES="$(python_list_literal "$LC_MAPF_BASE_DATA_MAZES" "$LC_MAPF_BASE_DATA_HOUSE" "$LC_MAPF_BASE_DATA_RANDOM" "$RESULTS_DIR/$CODE_ID/dataset" "$RESULTS_DIR/best_dataset")"
    EXPECTED_BATCH_SIZE_COUNT=5
    ;;
  base_candidate)
    TRAIN_DATA_FILES="$(python_list_literal "$LC_MAPF_BASE_DATA_MAZES" "$LC_MAPF_BASE_DATA_HOUSE" "$LC_MAPF_BASE_DATA_RANDOM" "$RESULTS_DIR/$CODE_ID/dataset")"
    EXPECTED_BATCH_SIZE_COUNT=4
    ;;
  *)
    echo "LC_MAPF_TRAIN_DATA_MODE must be 'base_candidate_best' or 'base_candidate', got '${LC_MAPF_TRAIN_DATA_MODE:-}'" >&2
    exit 1
    ;;
esac

IFS=',' read -r -a TRAIN_BATCH_SIZE_ITEMS <<< "$LC_MAPF_TRAIN_BATCH_SIZES"
TRAIN_BATCH_SIZE_COUNT=0
for item in "${TRAIN_BATCH_SIZE_ITEMS[@]}"; do
  item="${item//[[:space:]]/}"
  if [[ -n "$item" ]]; then
    TRAIN_BATCH_SIZE_COUNT=$((TRAIN_BATCH_SIZE_COUNT + 1))
  fi
done
if (( TRAIN_BATCH_SIZE_COUNT != EXPECTED_BATCH_SIZE_COUNT )); then
  echo "LC_MAPF_TRAIN_BATCH_SIZES has $TRAIN_BATCH_SIZE_COUNT entries, but LC_MAPF_TRAIN_DATA_MODE=${LC_MAPF_TRAIN_DATA_MODE:-base_candidate_best} requires $EXPECTED_BATCH_SIZE_COUNT" >&2
  exit 1
fi

echo "Train data mode: ${LC_MAPF_TRAIN_DATA_MODE:-base_candidate_best}"
echo "Train data files: $TRAIN_DATA_FILES"
case "${LC_MAPF_FREEZE_POLICY:-none}" in
  none|encoder|encoder_decoder_blocks|heads_only) ;;
  *) echo "LC_MAPF_FREEZE_POLICY must be none, encoder, encoder_decoder_blocks, or heads_only; got '${LC_MAPF_FREEZE_POLICY:-}'" >&2; exit 1 ;;
esac
if [[ "${LC_MAPF_FREEZE_POLICY:-none}" != "none" && "$LC_MAPF_RESET_OPTIMIZER_STATE" != "1" ]]; then
  echo "LC_MAPF_FREEZE_POLICY=${LC_MAPF_FREEZE_POLICY:-none} requires LC_MAPF_RESET_OPTIMIZER_STATE=1 for resumed finetuning" >&2
  exit 1
fi
if [[ "$LC_MAPF_LORA_ENABLED" == "1" && "${LC_MAPF_FREEZE_POLICY:-none}" != "none" ]]; then
  echo "LC_MAPF_LORA_ENABLED=1 requires LC_MAPF_FREEZE_POLICY=none" >&2
  exit 1
fi
if [[ "$LC_MAPF_LORA_ENABLED" == "1" && "$LC_MAPF_RESET_OPTIMIZER_STATE" != "1" ]]; then
  echo "LC_MAPF_LORA_ENABLED=1 requires LC_MAPF_RESET_OPTIMIZER_STATE=1 for resumed finetuning" >&2
  exit 1
fi
if [[ "$LC_MAPF_LORA_ENABLED" == "1" && "$LC_MAPF_LORA_MERGE_ON_SAVE" != "1" ]]; then
  echo "LC_MAPF_LORA_ENABLED=1 requires LC_MAPF_LORA_MERGE_ON_SAVE=1 for immediate benchmark compatibility" >&2
  exit 1
fi

echo "Train batch sizes: $LC_MAPF_TRAIN_BATCH_SIZES"
echo "Learning rate: ${LC_MAPF_LEARNING_RATE:-6e-4} min_lr=${LC_MAPF_MIN_LR:-6e-5}"
echo "Freeze policy: ${LC_MAPF_FREEZE_POLICY:-none}"
echo "LoRA: enabled=$LC_MAPF_LORA_ENABLED rank=${LC_MAPF_LORA_RANK:-4} alpha=${LC_MAPF_LORA_ALPHA:-8.0} dropout=${LC_MAPF_LORA_DROPOUT:-0.0} target=${LC_MAPF_LORA_TARGET_PRESET:-decoder_action} merge_on_save=$LC_MAPF_LORA_MERGE_ON_SAVE"
echo "Checkpoint selection: enabled=$LC_MAPF_CHECKPOINT_SELECTION_ENABLED stride_steps=$LC_MAPF_CHECKPOINT_SELECTION_STRIDE_STEPS include_final=$LC_MAPF_CHECKPOINT_SELECTION_INCLUDE_FINAL benchmark_all=$LC_MAPF_CHECKPOINT_SELECTION_BENCHMARK_ALL metric=$LC_MAPF_CHECKPOINT_SELECTION_METRIC mode=$LC_MAPF_CHECKPOINT_SELECTION_MODE timeout=$LC_MAPF_CHECKPOINT_SELECTION_TIMEOUT"

ensure_baseline_benchmarks

if (( TRAIN_GPUS > 1 )); then
  TRAIN_LAUNCH=(uv run torchrun --standalone --nproc_per_node="$TRAIN_GPUS" train.py)
else
  TRAIN_LAUNCH=(uv run train.py)
fi

"${TRAIN_LAUNCH[@]}" \
  --init_from=resume \
  --dropout=0.0 \
  --finetune_steps="$LC_MAPF_FINETUNE_STEPS" \
  --resume_ckpt="$RESULTS_DIR/best_results/best_checkpoint.pt" \
  --eval_interval="$LC_MAPF_EVAL_INTERVAL" \
  --ckpt_every_n_eval="$LC_MAPF_CKPT_EVERY_N_EVAL" \
  --learning_rate="${LC_MAPF_LEARNING_RATE:-6e-4}" \
  --min_lr="${LC_MAPF_MIN_LR:-6e-5}" \
  --reset_optimizer_state="$LC_MAPF_RESET_OPTIMIZER_STATE" \
  --kl_weight="$LC_MAPF_KL_WEIGHT" \
  --kl_temperature="$LC_MAPF_KL_TEMPERATURE" \
  --kl_teacher_ckpt="$LC_MAPF_KL_TEACHER_CKPT" \
  --kl_mask_invalid_targets="$LC_MAPF_KL_MASK_INVALID_TARGETS" \
  --freeze_policy="${LC_MAPF_FREEZE_POLICY:-none}" \
  --lora_enabled="$LC_MAPF_LORA_ENABLED" \
  --lora_rank="${LC_MAPF_LORA_RANK:-4}" \
  --lora_alpha="${LC_MAPF_LORA_ALPHA:-8.0}" \
  --lora_dropout="${LC_MAPF_LORA_DROPOUT:-0.0}" \
  --lora_target_preset="${LC_MAPF_LORA_TARGET_PRESET:-decoder_action}" \
  --lora_merge_on_save="$LC_MAPF_LORA_MERGE_ON_SAVE" \
  --train_dir="$RESULTS_DIR/$CODE_ID/train_dir" \
  --exp_dir_name=exp_dir \
  --train_data_files="$TRAIN_DATA_FILES" \
  --batch_sizes="$LC_MAPF_TRAIN_BATCH_SIZES" \
  --enforce_total_batch_size="$LC_MAPF_ENFORCE_TOTAL_BATCH_SIZE"

if [[ "$LC_MAPF_CHECKPOINT_SELECTION_ENABLED" == "1" ]]; then
  cd "$PROJECT_ROOT"
  uv run python run_scripts/lc_mapf_checkpoint_selection.py \
    --project-root="$PROJECT_ROOT" \
    --checkpoint-dir="$RESULTS_DIR/$CODE_ID/train_dir/exp_dir" \
    --official-eval-root="$RESULTS_DIR/$CODE_ID/eval_results" \
    --selection-root="$RESULTS_DIR/$CODE_ID/checkpoint_selection" \
    --base-path="$LC_MAPF_BENCHMARK_BASE_PATH" \
    --folders="$LC_MAPF_BENCHMARK_FOLDERS" \
    --use-cs-pibt="$LC_MAPF_USE_CS_PIBT" \
    --workers-per-device="$LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE" \
    --stride-steps="$LC_MAPF_CHECKPOINT_SELECTION_STRIDE_STEPS" \
    --include-final="$LC_MAPF_CHECKPOINT_SELECTION_INCLUDE_FINAL" \
    --benchmark-all="$LC_MAPF_CHECKPOINT_SELECTION_BENCHMARK_ALL" \
    --metric="$LC_MAPF_CHECKPOINT_SELECTION_METRIC" \
    --mode="$LC_MAPF_CHECKPOINT_SELECTION_MODE" \
    --timeout-seconds="$LC_MAPF_CHECKPOINT_SELECTION_TIMEOUT"
else
  cd "$PROJECT_ROOT/LC-MAPF"
  uv run benchmark.py \
    --base_path="$LC_MAPF_BENCHMARK_BASE_PATH" \
    --folders="$LC_MAPF_BENCHMARK_FOLDERS" \
    --weights_path="$(bash "$PROJECT_ROOT/run_scripts/utils/get_last_ckpt.sh" "$RESULTS_DIR/$CODE_ID/train_dir/exp_dir")" \
    --eval_root="$RESULTS_DIR/$CODE_ID/eval_results" \
    --eval_name='' \
    --save_animations=False \
    --use_cs_pibt="$LC_MAPF_USE_CS_PIBT" \
    "${LC_MAPF_BENCHMARK_DEVICE_ARGS[@]}" \
    --workers_per_device="$LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE"
fi

write_duration_flag "$END_FLAG"
