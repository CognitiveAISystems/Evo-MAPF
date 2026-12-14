"""Runtime configuration for LC-MAPF experiment stages.

Defaults preserve the production pipeline. Launch env vars provide the run's
static configuration; optional live overrides are read from
LC_MAPF_RUNTIME_OVERRIDES when LC_MAPF_LIVE_OVERRIDES is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import yaml


FREEZE_POLICIES = {"none", "encoder", "encoder_decoder_blocks", "heads_only"}
LORA_TARGET_PRESETS = {"decoder_action", "all_transformer", "heads_only"}


@dataclass(frozen=True)
class RuntimeConfig:
    validate_size_start: int = 24
    validate_size_end: int = 33
    validate_size_step: int = 2
    validate_num_map_seeds: int = 20
    validate_num_scenario_seeds: int = 2
    lacam_workers: int = 8
    connectivity_threshold: float = 0.1
    lacam_success_threshold: float = 0.5
    adversarial_gap_threshold: float = 0.3
    finetune_steps: int = 20000
    eval_interval: int = 1000
    ckpt_every_n_eval: int = 1
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    reset_optimizer_state: bool = False
    kl_weight: float = 0.0
    kl_temperature: float = 1.0
    kl_teacher_ckpt: str = ""
    kl_mask_invalid_targets: bool = True
    freeze_policy: str = "none"
    lora_enabled: bool = False
    lora_rank: int = 4
    lora_alpha: float = 8.0
    lora_dropout: float = 0.0
    lora_target_preset: str = "decoder_action"
    lora_merge_on_save: bool = True
    train_batch_sizes: tuple[int, ...] = (17, 6, 6, 1, 2)
    train_data_mode: str = "base_candidate_best"
    enforce_total_batch_size: int = 32
    gt_data_per_file: int = 205
    gt_total_files: int = 10
    gt_num_agents: int = 32
    gt_workers: int = 8
    gt_max_retry: int = 5
    dataset_samples_per_file: int = 8192
    dataset_workers: int = 8
    benchmark_base_path: str = "eval_configs"
    benchmark_folders: tuple[str, ...] = ("04-movingai", "07-warehouse")
    benchmark_devices: str = "auto"
    benchmark_workers_per_device: int = 1
    use_cs_pibt: bool = False
    train_benchmark_wait_step: int = 600
    train_benchmark_timeout: int = 86_400
    checkpoint_selection_enabled: bool = False
    checkpoint_selection_stride_steps: int = 2000
    checkpoint_selection_include_final: bool = True
    checkpoint_selection_benchmark_all: bool = False
    checkpoint_selection_metric: str = "avg_soc"
    checkpoint_selection_mode: str = "min"
    checkpoint_selection_timeout: int = 7200

    def __post_init__(self) -> None:
        if self.validate_size_start >= self.validate_size_end:
            raise ValueError("validate_size_start must be less than validate_size_end")
        if self.kl_weight < 0:
            raise ValueError("kl_weight must be non-negative")
        if self.kl_temperature <= 0:
            raise ValueError("kl_temperature must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.min_lr <= 0:
            raise ValueError("min_lr must be positive")
        if self.min_lr > self.learning_rate:
            raise ValueError("min_lr must be less than or equal to learning_rate")
        if self.freeze_policy not in FREEZE_POLICIES:
            raise ValueError(f"freeze_policy must be one of {sorted(FREEZE_POLICIES)}")
        if self.freeze_policy != "none" and not self.reset_optimizer_state:
            raise ValueError("freeze_policy requires reset_optimizer_state=true")
        if self.lora_rank <= 0:
            raise ValueError("lora_rank must be positive")
        if self.lora_alpha <= 0:
            raise ValueError("lora_alpha must be positive")
        if self.lora_dropout < 0 or self.lora_dropout >= 1:
            raise ValueError("lora_dropout must be in [0, 1)")
        if self.lora_target_preset not in LORA_TARGET_PRESETS:
            raise ValueError(f"lora_target_preset must be one of {sorted(LORA_TARGET_PRESETS)}")
        if self.lora_enabled and self.freeze_policy != "none":
            raise ValueError("lora_enabled requires freeze_policy=none")
        if self.lora_enabled and not self.reset_optimizer_state:
            raise ValueError("lora_enabled requires reset_optimizer_state=true")
        if self.lora_enabled and not self.lora_merge_on_save:
            raise ValueError("lora_enabled requires lora_merge_on_save=true for benchmark compatibility")
        if self.benchmark_workers_per_device <= 0:
            raise ValueError("benchmark_workers_per_device must be positive")
        if self.checkpoint_selection_stride_steps <= 0:
            raise ValueError("checkpoint_selection_stride_steps must be positive")
        if self.checkpoint_selection_timeout <= 0:
            raise ValueError("checkpoint_selection_timeout must be positive")
        if self.checkpoint_selection_metric != "avg_soc":
            raise ValueError("checkpoint_selection_metric must be avg_soc")
        if self.checkpoint_selection_mode not in {"min", "max"}:
            raise ValueError("checkpoint_selection_mode must be min or max")

    def as_env(self) -> dict[str, str]:
        return {
            "LC_MAPF_VALIDATE_SIZE_START": str(self.validate_size_start),
            "LC_MAPF_VALIDATE_SIZE_END": str(self.validate_size_end),
            "LC_MAPF_VALIDATE_SIZE_STEP": str(self.validate_size_step),
            "LC_MAPF_VALIDATE_NUM_MAP_SEEDS": str(self.validate_num_map_seeds),
            "LC_MAPF_VALIDATE_NUM_SCENARIO_SEEDS": str(self.validate_num_scenario_seeds),
            "LC_MAPF_LACAM_WORKERS": str(self.lacam_workers),
            "LC_MAPF_CONNECTIVITY_THRESHOLD": str(self.connectivity_threshold),
            "LC_MAPF_LACAM_SUCCESS_THRESHOLD": str(self.lacam_success_threshold),
            "LC_MAPF_GAP_THRESHOLD": str(self.adversarial_gap_threshold),
            "LC_MAPF_FINETUNE_STEPS": str(self.finetune_steps),
            "LC_MAPF_EVAL_INTERVAL": str(self.eval_interval),
            "LC_MAPF_CKPT_EVERY_N_EVAL": str(self.ckpt_every_n_eval),
            "LC_MAPF_LEARNING_RATE": str(self.learning_rate),
            "LC_MAPF_MIN_LR": str(self.min_lr),
            "LC_MAPF_RESET_OPTIMIZER_STATE": "1" if self.reset_optimizer_state else "0",
            "LC_MAPF_KL_WEIGHT": str(self.kl_weight),
            "LC_MAPF_KL_TEMPERATURE": str(self.kl_temperature),
            "LC_MAPF_KL_TEACHER_CKPT": self.kl_teacher_ckpt,
            "LC_MAPF_KL_MASK_INVALID_TARGETS": "1" if self.kl_mask_invalid_targets else "0",
            "LC_MAPF_FREEZE_POLICY": self.freeze_policy,
            "LC_MAPF_LORA_ENABLED": "1" if self.lora_enabled else "0",
            "LC_MAPF_LORA_RANK": str(self.lora_rank),
            "LC_MAPF_LORA_ALPHA": str(self.lora_alpha),
            "LC_MAPF_LORA_DROPOUT": str(self.lora_dropout),
            "LC_MAPF_LORA_TARGET_PRESET": self.lora_target_preset,
            "LC_MAPF_LORA_MERGE_ON_SAVE": "1" if self.lora_merge_on_save else "0",
            "LC_MAPF_TRAIN_BATCH_SIZES": ",".join(str(v) for v in self.train_batch_sizes),
            "LC_MAPF_TRAIN_DATA_MODE": self.train_data_mode,
            "LC_MAPF_ENFORCE_TOTAL_BATCH_SIZE": str(self.enforce_total_batch_size),
            "LC_MAPF_GT_DATA_PER_FILE": str(self.gt_data_per_file),
            "LC_MAPF_GT_TOTAL_FILES": str(self.gt_total_files),
            "LC_MAPF_GT_NUM_AGENTS": str(self.gt_num_agents),
            "LC_MAPF_GT_WORKERS": str(self.gt_workers),
            "LC_MAPF_GT_MAX_RETRY": str(self.gt_max_retry),
            "LC_MAPF_DATASET_SAMPLES_PER_FILE": str(self.dataset_samples_per_file),
            "LC_MAPF_DATASET_WORKERS": str(self.dataset_workers),
            "LC_MAPF_BENCHMARK_BASE_PATH": self.benchmark_base_path,
            "LC_MAPF_BENCHMARK_FOLDERS": ",".join(self.benchmark_folders),
            "LC_MAPF_BENCHMARK_DEVICES": self.benchmark_devices,
            "LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE": str(self.benchmark_workers_per_device),
            "LC_MAPF_USE_CS_PIBT": "1" if self.use_cs_pibt else "0",
            "LC_MAPF_TRAIN_BENCHMARK_WAIT_STEP": str(self.train_benchmark_wait_step),
            "LC_MAPF_TRAIN_BENCHMARK_TIMEOUT": str(self.train_benchmark_timeout),
            "LC_MAPF_CHECKPOINT_SELECTION_ENABLED": "1" if self.checkpoint_selection_enabled else "0",
            "LC_MAPF_CHECKPOINT_SELECTION_STRIDE_STEPS": str(self.checkpoint_selection_stride_steps),
            "LC_MAPF_CHECKPOINT_SELECTION_INCLUDE_FINAL": "1" if self.checkpoint_selection_include_final else "0",
            "LC_MAPF_CHECKPOINT_SELECTION_BENCHMARK_ALL": "1" if self.checkpoint_selection_benchmark_all else "0",
            "LC_MAPF_CHECKPOINT_SELECTION_METRIC": self.checkpoint_selection_metric,
            "LC_MAPF_CHECKPOINT_SELECTION_MODE": self.checkpoint_selection_mode,
            "LC_MAPF_CHECKPOINT_SELECTION_TIMEOUT": str(self.checkpoint_selection_timeout),
        }


_FIELD_ENV = {
    "validate_size_start": "LC_MAPF_VALIDATE_SIZE_START",
    "validate_size_end": "LC_MAPF_VALIDATE_SIZE_END",
    "validate_size_step": "LC_MAPF_VALIDATE_SIZE_STEP",
    "validate_num_map_seeds": "LC_MAPF_VALIDATE_NUM_MAP_SEEDS",
    "validate_num_scenario_seeds": "LC_MAPF_VALIDATE_NUM_SCENARIO_SEEDS",
    "lacam_workers": "LC_MAPF_LACAM_WORKERS",
    "connectivity_threshold": "LC_MAPF_CONNECTIVITY_THRESHOLD",
    "lacam_success_threshold": "LC_MAPF_LACAM_SUCCESS_THRESHOLD",
    "adversarial_gap_threshold": "LC_MAPF_GAP_THRESHOLD",
    "finetune_steps": "LC_MAPF_FINETUNE_STEPS",
    "eval_interval": "LC_MAPF_EVAL_INTERVAL",
    "ckpt_every_n_eval": "LC_MAPF_CKPT_EVERY_N_EVAL",
    "learning_rate": "LC_MAPF_LEARNING_RATE",
    "min_lr": "LC_MAPF_MIN_LR",
    "reset_optimizer_state": "LC_MAPF_RESET_OPTIMIZER_STATE",
    "kl_weight": "LC_MAPF_KL_WEIGHT",
    "kl_temperature": "LC_MAPF_KL_TEMPERATURE",
    "kl_teacher_ckpt": "LC_MAPF_KL_TEACHER_CKPT",
    "kl_mask_invalid_targets": "LC_MAPF_KL_MASK_INVALID_TARGETS",
    "freeze_policy": "LC_MAPF_FREEZE_POLICY",
    "lora_enabled": "LC_MAPF_LORA_ENABLED",
    "lora_rank": "LC_MAPF_LORA_RANK",
    "lora_alpha": "LC_MAPF_LORA_ALPHA",
    "lora_dropout": "LC_MAPF_LORA_DROPOUT",
    "lora_target_preset": "LC_MAPF_LORA_TARGET_PRESET",
    "lora_merge_on_save": "LC_MAPF_LORA_MERGE_ON_SAVE",
    "train_batch_sizes": "LC_MAPF_TRAIN_BATCH_SIZES",
    "train_data_mode": "LC_MAPF_TRAIN_DATA_MODE",
    "enforce_total_batch_size": "LC_MAPF_ENFORCE_TOTAL_BATCH_SIZE",
    "gt_data_per_file": "LC_MAPF_GT_DATA_PER_FILE",
    "gt_total_files": "LC_MAPF_GT_TOTAL_FILES",
    "gt_num_agents": "LC_MAPF_GT_NUM_AGENTS",
    "gt_workers": "LC_MAPF_GT_WORKERS",
    "gt_max_retry": "LC_MAPF_GT_MAX_RETRY",
    "dataset_samples_per_file": "LC_MAPF_DATASET_SAMPLES_PER_FILE",
    "dataset_workers": "LC_MAPF_DATASET_WORKERS",
    "benchmark_base_path": "LC_MAPF_BENCHMARK_BASE_PATH",
    "benchmark_folders": "LC_MAPF_BENCHMARK_FOLDERS",
    "benchmark_devices": "LC_MAPF_BENCHMARK_DEVICES",
    "benchmark_workers_per_device": "LC_MAPF_BENCHMARK_WORKERS_PER_DEVICE",
    "use_cs_pibt": "LC_MAPF_USE_CS_PIBT",
    "train_benchmark_wait_step": "LC_MAPF_TRAIN_BENCHMARK_WAIT_STEP",
    "train_benchmark_timeout": "LC_MAPF_TRAIN_BENCHMARK_TIMEOUT",
    "checkpoint_selection_enabled": "LC_MAPF_CHECKPOINT_SELECTION_ENABLED",
    "checkpoint_selection_stride_steps": "LC_MAPF_CHECKPOINT_SELECTION_STRIDE_STEPS",
    "checkpoint_selection_include_final": "LC_MAPF_CHECKPOINT_SELECTION_INCLUDE_FINAL",
    "checkpoint_selection_benchmark_all": "LC_MAPF_CHECKPOINT_SELECTION_BENCHMARK_ALL",
    "checkpoint_selection_metric": "LC_MAPF_CHECKPOINT_SELECTION_METRIC",
    "checkpoint_selection_mode": "LC_MAPF_CHECKPOINT_SELECTION_MODE",
    "checkpoint_selection_timeout": "LC_MAPF_CHECKPOINT_SELECTION_TIMEOUT",
}

_CHECKPOINT_SELECTION_OVERRIDE_KEYS = {
    "enabled": "checkpoint_selection_enabled",
    "stride_steps": "checkpoint_selection_stride_steps",
    "include_final": "checkpoint_selection_include_final",
    "benchmark_all_checkpoints": "checkpoint_selection_benchmark_all",
    "metric": "checkpoint_selection_metric",
    "mode": "checkpoint_selection_mode",
    "timeout_seconds": "checkpoint_selection_timeout",
}

_OVERRIDE_KEYS = {
    ("validation", "size_start"): "validate_size_start",
    ("validation", "size_end"): "validate_size_end",
    ("validation", "size_step"): "validate_size_step",
    ("validation", "num_map_seeds"): "validate_num_map_seeds",
    ("validation", "num_scenario_seeds"): "validate_num_scenario_seeds",
    ("validation", "lacam_workers"): "lacam_workers",
    ("thresholds", "connectivity"): "connectivity_threshold",
    ("thresholds", "lacam_success"): "lacam_success_threshold",
    ("thresholds", "adversarial_gap"): "adversarial_gap_threshold",
    ("training", "finetune_steps"): "finetune_steps",
    ("training", "eval_interval"): "eval_interval",
    ("training", "ckpt_every_n_eval"): "ckpt_every_n_eval",
    ("training", "learning_rate"): "learning_rate",
    ("training", "min_lr"): "min_lr",
    ("training", "reset_optimizer_state"): "reset_optimizer_state",
    ("training", "kl_weight"): "kl_weight",
    ("training", "kl_temperature"): "kl_temperature",
    ("training", "kl_teacher_ckpt"): "kl_teacher_ckpt",
    ("training", "kl_mask_invalid_targets"): "kl_mask_invalid_targets",
    ("training", "freeze_policy"): "freeze_policy",
    ("training", "lora_enabled"): "lora_enabled",
    ("training", "lora_rank"): "lora_rank",
    ("training", "lora_alpha"): "lora_alpha",
    ("training", "lora_dropout"): "lora_dropout",
    ("training", "lora_target_preset"): "lora_target_preset",
    ("training", "lora_merge_on_save"): "lora_merge_on_save",
    ("training", "batch_sizes"): "train_batch_sizes",
    ("training", "data_mode"): "train_data_mode",
    ("training", "enforce_total_batch_size"): "enforce_total_batch_size",
    ("dataset_generation", "gt_data_per_file"): "gt_data_per_file",
    ("dataset_generation", "gt_total_files"): "gt_total_files",
    ("dataset_generation", "gt_num_agents"): "gt_num_agents",
    ("dataset_generation", "gt_workers"): "gt_workers",
    ("dataset_generation", "gt_max_retry"): "gt_max_retry",
    ("dataset_generation", "dataset_samples_per_file"): "dataset_samples_per_file",
    ("dataset_generation", "dataset_workers"): "dataset_workers",
    ("benchmark", "base_path"): "benchmark_base_path",
    ("benchmark", "folders"): "benchmark_folders",
    ("benchmark", "devices"): "benchmark_devices",
    ("benchmark", "workers_per_device"): "benchmark_workers_per_device",
    ("lc_mapf", "use_cs_pibt"): "use_cs_pibt",
    ("waits", "train_benchmark_wait_step"): "train_benchmark_wait_step",
    ("waits", "train_benchmark_timeout"): "train_benchmark_timeout",
}

_INT_FIELDS = {
    "validate_size_start",
    "validate_size_end",
    "validate_size_step",
    "validate_num_map_seeds",
    "validate_num_scenario_seeds",
    "lacam_workers",
    "finetune_steps",
    "eval_interval",
    "ckpt_every_n_eval",
    "lora_rank",
    "enforce_total_batch_size",
    "gt_data_per_file",
    "gt_total_files",
    "gt_num_agents",
    "gt_workers",
    "gt_max_retry",
    "dataset_samples_per_file",
    "dataset_workers",
    "benchmark_workers_per_device",
    "train_benchmark_wait_step",
    "train_benchmark_timeout",
    "checkpoint_selection_stride_steps",
    "checkpoint_selection_timeout",
}
_FLOAT_FIELDS = {
    "connectivity_threshold",
    "lacam_success_threshold",
    "adversarial_gap_threshold",
    "kl_weight",
    "kl_temperature",
    "learning_rate",
    "min_lr",
    "lora_alpha",
    "lora_dropout",
}
_STRING_FIELDS = {"benchmark_base_path", "checkpoint_selection_metric", "checkpoint_selection_mode"}
_OPTIONAL_STRING_FIELDS = {"kl_teacher_ckpt", "benchmark_devices"}
_BOOL_FIELDS = {
    "use_cs_pibt",
    "reset_optimizer_state",
    "kl_mask_invalid_targets",
    "lora_enabled",
    "lora_merge_on_save",
    "checkpoint_selection_enabled",
    "checkpoint_selection_include_final",
    "checkpoint_selection_benchmark_all",
}
_TRAIN_DATA_MODES = {"base_candidate_best", "base_candidate"}


def _truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        digits = text[1:] if text.startswith(("+", "-")) else text
        if not digits.isdecimal():
            raise ValueError(f"{field} must be an integer")
        parsed = int(text)
    else:
        raise ValueError(f"{field} must be an integer")
    if parsed <= 0:
        raise ValueError(f"{field} must be positive")
    return parsed


def _parse_float(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number") from exc
    if parsed < 0:
        raise ValueError(f"{field} must be non-negative")
    return parsed


def _parse_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _parse_optional_string(value: Any, field: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    return value.strip()


def _parse_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{field} must be a boolean")


def _parse_string_list(value: Any, field: str) -> tuple[str, ...]:
    if isinstance(value, str):
        parts: list[Any] = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        raise ValueError(f"{field} must be a comma-separated string or list of strings")
    if not parts:
        raise ValueError(f"{field} must not be empty")
    parsed = []
    for part in parts:
        if not isinstance(part, str) or not part.strip():
            raise ValueError(f"{field} entries must be non-empty strings")
        text = part.strip()
        if text.startswith("/") or ".." in text.split("/"):
            raise ValueError(f"{field} entries must be relative benchmark folder names")
        parsed.append(text)
    return tuple(parsed)


def _parse_train_data_mode(value: Any, field: str = "train_data_mode") -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be one of {sorted(_TRAIN_DATA_MODES)}")
    parsed = value.strip()
    if parsed not in _TRAIN_DATA_MODES:
        raise ValueError(f"{field} must be one of {sorted(_TRAIN_DATA_MODES)}")
    return parsed


def _parse_freeze_policy(value: Any, field: str = "freeze_policy") -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be one of {sorted(FREEZE_POLICIES)}")
    parsed = value.strip().lower()
    if parsed not in FREEZE_POLICIES:
        raise ValueError(f"{field} must be one of {sorted(FREEZE_POLICIES)}")
    return parsed


def _parse_lora_target_preset(value: Any, field: str = "lora_target_preset") -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be one of {sorted(LORA_TARGET_PRESETS)}")
    parsed = value.strip().lower()
    if parsed not in LORA_TARGET_PRESETS:
        raise ValueError(f"{field} must be one of {sorted(LORA_TARGET_PRESETS)}")
    return parsed


def _parse_batch_sizes(value: Any, field: str = "train_batch_sizes") -> tuple[int, ...]:
    if isinstance(value, str):
        parts: list[Any] = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        raise ValueError(f"{field} must be a comma-separated string or list of integers")
    if not parts:
        raise ValueError(f"{field} must not be empty")
    return tuple(_parse_int(part, field) for part in parts)


def _parse_field(field: str, value: Any) -> Any:
    if field in _INT_FIELDS:
        return _parse_int(value, field)
    if field in _FLOAT_FIELDS:
        return _parse_float(value, field)
    if field in _STRING_FIELDS:
        return _parse_string(value, field)
    if field in _OPTIONAL_STRING_FIELDS:
        return _parse_optional_string(value, field)
    if field in _BOOL_FIELDS:
        return _parse_bool(value, field)
    if field == "freeze_policy":
        return _parse_freeze_policy(value, field)
    if field == "lora_target_preset":
        return _parse_lora_target_preset(value, field)
    if field == "train_batch_sizes":
        return _parse_batch_sizes(value, field)
    if field == "train_data_mode":
        return _parse_train_data_mode(value, field)
    if field == "benchmark_folders":
        return _parse_string_list(value, field)
    raise KeyError(field)


def _from_env() -> RuntimeConfig:
    values = RuntimeConfig().__dict__.copy()
    for field, env_name in _FIELD_ENV.items():
        if env_name in os.environ:
            values[field] = _parse_field(field, os.environ[env_name])
    return RuntimeConfig(**values)


def _read_overrides(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    overrides_path = Path(path).expanduser()
    if not overrides_path.exists():
        return {}
    with overrides_path.open("r") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Runtime overrides must be a YAML mapping: {overrides_path}")
    return data


def _apply_overrides(config: RuntimeConfig, overrides: dict[str, Any]) -> RuntimeConfig:
    values = config.__dict__.copy()
    for (section, key), field in _OVERRIDE_KEYS.items():
        section_data = overrides.get(section, {})
        if section_data is None:
            continue
        if not isinstance(section_data, dict):
            raise ValueError(f"runtime override section '{section}' must be a mapping")
        if key in section_data:
            values[field] = _parse_field(field, section_data[key])

    training = overrides.get("training", {})
    if training is not None:
        if not isinstance(training, dict):
            raise ValueError("runtime override section 'training' must be a mapping")
        selection = training.get("checkpoint_selection", {})
        if selection is not None:
            if not isinstance(selection, dict):
                raise ValueError("runtime override section 'training.checkpoint_selection' must be a mapping")
            for key, field in _CHECKPOINT_SELECTION_OVERRIDE_KEYS.items():
                if key in selection:
                    values[field] = _parse_field(field, selection[key])
    return RuntimeConfig(**values)


def load_runtime_config(*, live_overrides: bool | None = None) -> RuntimeConfig:
    config = _from_env()
    live = _truthy(os.environ.get("LC_MAPF_LIVE_OVERRIDES")) if live_overrides is None else live_overrides
    if not live:
        return config
    overrides = _read_overrides(os.environ.get("LC_MAPF_RUNTIME_OVERRIDES"))
    return _apply_overrides(config, overrides)
