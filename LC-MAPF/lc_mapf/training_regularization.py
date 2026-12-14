from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

from lc_mapf.model import Config, LCMAPF


FREEZE_POLICIES = {"none", "encoder", "encoder_decoder_blocks", "heads_only"}
LORA_TARGET_PRESETS = {"decoder_action", "all_transformer", "heads_only"}


def strip_prefix_from_state_dict(state_dict, prefix="_orig_mod."):
    """Return a state dict with optional torch.compile prefixes removed."""
    return {
        (key[len(prefix):] if key.startswith(prefix) else key): value
        for key, value in state_dict.items()
    }


def load_teacher_model(checkpoint_path, device):
    """Load a frozen LC-MAPF teacher model from a training checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_args = checkpoint["model_args"]
    model = LCMAPF(Config(**model_args))
    state_dict = strip_prefix_from_state_dict(checkpoint["model"])
    if checkpoint_uses_unmerged_lora_state(checkpoint):
        lora = checkpoint_lora_metadata(checkpoint)
        apply_lora_adapters(
            model,
            enabled=True,
            rank=lora["lora_rank"],
            alpha=lora["lora_alpha"],
            dropout=lora["lora_dropout"],
            target_preset=lora["lora_target_preset"],
        )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class LoRALinear(nn.Module):
    """Low-rank adapter wrapper for a Linear layer, with merge support."""

    def __init__(self, base_linear, rank, alpha, dropout):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"lora_rank must be positive, got {rank}")
        if alpha <= 0:
            raise ValueError(f"lora_alpha must be positive, got {alpha}")
        if dropout < 0 or dropout >= 1:
            raise ValueError(f"lora_dropout must be in [0, 1), got {dropout}")

        self.base_linear = base_linear
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.lora_dropout = nn.Dropout(float(dropout))
        self.lora_a = nn.Linear(base_linear.in_features, self.rank, bias=False)
        self.lora_b = nn.Linear(self.rank, base_linear.out_features, bias=False)

        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)
        for parameter in self.base_linear.parameters():
            parameter.requires_grad_(False)

    def forward(self, x):
        return self.base_linear(x) + self.lora_b(self.lora_a(self.lora_dropout(x))) * self.scaling

    def merged_weight(self):
        delta = self.lora_b.weight @ self.lora_a.weight
        return self.base_linear.weight + delta.to(self.base_linear.weight.dtype) * self.scaling

    def merged_bias(self):
        if self.base_linear.bias is None:
            return None
        return self.base_linear.bias


def _set_all_trainable(model, trainable):
    for parameter in model.parameters():
        parameter.requires_grad_(trainable)


def _set_prefix_trainable(model, prefixes, trainable):
    prefixes = tuple(prefixes)
    for name, parameter in model.named_parameters():
        if name.startswith(prefixes):
            parameter.requires_grad_(trainable)


def get_parameter_trainability_summary(model):
    """Return counts and names for parameters that remain trainable."""
    total = 0
    trainable = 0
    trainable_names = []
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
            trainable_names.append(name)
    return {
        "total_param_count": total,
        "trainable_param_count": trainable,
        "frozen_param_count": total - trainable,
        "trainable_parameter_names": trainable_names,
    }


def normalize_freeze_policy(freeze_policy, *, label="freeze_policy"):
    """Normalize and validate a freeze-policy value."""
    policy = str(freeze_policy or "none").strip().lower()
    if policy not in FREEZE_POLICIES:
        valid = ", ".join(sorted(FREEZE_POLICIES))
        raise ValueError(f"Unknown {label}={freeze_policy!r}; expected one of: {valid}")
    return policy


def normalize_lora_target_preset(target_preset, *, label="lora_target_preset"):
    """Normalize and validate a LoRA target preset."""
    preset = str(target_preset or "decoder_action").strip().lower()
    if preset not in LORA_TARGET_PRESETS:
        valid = ", ".join(sorted(LORA_TARGET_PRESETS))
        raise ValueError(f"Unknown {label}={target_preset!r}; expected one of: {valid}")
    return preset


def validate_lora_config(enabled, rank, alpha, dropout, target_preset):
    """Validate and normalize LoRA settings."""
    preset = normalize_lora_target_preset(target_preset)
    rank = int(rank)
    alpha = float(alpha)
    dropout = float(dropout)
    if enabled:
        if rank <= 0:
            raise ValueError(f"lora_rank must be positive, got {rank}")
        if alpha <= 0:
            raise ValueError(f"lora_alpha must be positive, got {alpha}")
        if dropout < 0 or dropout >= 1:
            raise ValueError(f"lora_dropout must be in [0, 1), got {dropout}")
    return {
        "lora_enabled": bool(enabled),
        "lora_rank": rank,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "lora_target_preset": preset,
    }


def checkpoint_freeze_policy(checkpoint):
    """Return the freeze policy saved in a checkpoint, defaulting old checkpoints to none."""
    config = checkpoint.get("config", {})
    if not isinstance(config, dict):
        return "none"
    return normalize_freeze_policy(config.get("freeze_policy", "none"), label="checkpoint freeze_policy")


def checkpoint_lora_metadata(checkpoint):
    """Return LoRA checkpoint metadata with old checkpoints defaulting to plain weights."""
    config = checkpoint.get("config", {})
    if not isinstance(config, dict):
        config = {}
    return {
        "lora_enabled": bool(config.get("lora_enabled", False)),
        "lora_rank": int(config.get("lora_rank", 4)),
        "lora_alpha": float(config.get("lora_alpha", 8.0)),
        "lora_dropout": float(config.get("lora_dropout", 0.0)),
        "lora_target_preset": normalize_lora_target_preset(
            config.get("lora_target_preset", "decoder_action"),
            label="checkpoint lora_target_preset",
        ),
        "lora_merge_on_save": bool(config.get("lora_merge_on_save", True)),
        "checkpoint_model_format": config.get("checkpoint_model_format", "plain"),
        "checkpoint_optimizer_format": config.get("checkpoint_optimizer_format", "plain"),
    }


def checkpoint_uses_unmerged_lora_state(checkpoint):
    """Return whether checkpoint['model'] contains LoRA wrapper parameters."""
    metadata = checkpoint_lora_metadata(checkpoint)
    if metadata["checkpoint_model_format"] == "lora_unmerged":
        return True
    state_dict = checkpoint.get("model", {})
    return any(
        ".lora_a." in key or ".lora_b." in key or ".base_linear." in key
        for key in state_dict
    )


def validate_optimizer_state_resume_compatibility(
    checkpoint,
    requested_freeze_policy,
    *,
    lora_enabled=False,
):
    """Validate optimizer state compatibility for freeze and LoRA resume modes."""
    checkpoint_policy = checkpoint_freeze_policy(checkpoint)
    requested_policy = normalize_freeze_policy(requested_freeze_policy, label="requested freeze_policy")
    if checkpoint_policy != requested_policy:
        raise ValueError(
            "Cannot load checkpoint optimizer state with freeze_policy="
            f"{requested_policy!r}; checkpoint was saved with freeze_policy="
            f"{checkpoint_policy!r}. Use --reset_optimizer_state=1."
        )

    metadata = checkpoint_lora_metadata(checkpoint)
    optimizer_format = metadata["checkpoint_optimizer_format"]
    if optimizer_format == "lora_adapter":
        if lora_enabled and checkpoint_uses_unmerged_lora_state(checkpoint):
            return checkpoint_policy
        raise ValueError(
            "Cannot load checkpoint optimizer state saved for LoRA adapter parameters into this training run. "
            "Use --reset_optimizer_state=1."
        )
    if optimizer_format == "reset_required":
        raise ValueError(
            "Checkpoint was saved without a resumable optimizer state. "
            "Use --reset_optimizer_state=1."
        )
    if lora_enabled:
        raise ValueError(
            "Cannot load plain checkpoint optimizer state into a LoRA adapter finetuning run. "
            "Use --reset_optimizer_state=1 or resume an unmerged LoRA checkpoint."
        )
    return checkpoint_policy


def validate_optimizer_state_freeze_policy(checkpoint, requested_freeze_policy):
    """Backward-compatible alias for optimizer resume validation."""
    return validate_optimizer_state_resume_compatibility(checkpoint, requested_freeze_policy)


def apply_freeze_policy(model, freeze_policy):
    """Apply a named LC-MAPF finetuning freeze policy in place."""
    policy = normalize_freeze_policy(freeze_policy)

    if policy == "none":
        _set_all_trainable(model, True)
    elif policy == "encoder":
        _set_all_trainable(model, True)
        _set_prefix_trainable(model, ["representation_encoder."], False)
    elif policy == "encoder_decoder_blocks":
        _set_all_trainable(model, True)
        _set_prefix_trainable(
            model,
            [
                "representation_encoder.",
                "representation_decoder.transformer.h.",
                "representation_decoder.transformer.out_block.",
            ],
            False,
        )
    elif policy == "heads_only":
        _set_all_trainable(model, False)
        _set_prefix_trainable(
            model,
            [
                "action_head.",
                "representation_decoder.transformer.msg_head.",
                "msg_nbrs_embedding.",
                "coordinator.empty_msg_emb.",
            ],
            True,
        )

    summary = get_parameter_trainability_summary(model)
    summary["freeze_policy"] = policy
    return summary


def _lora_matches_preset(module_name, preset):
    if preset == "heads_only":
        return module_name in {
            "representation_decoder.transformer.msg_head",
            "action_head",
        }
    if preset == "decoder_action":
        return (
            module_name.startswith("representation_decoder.transformer.h.")
            or module_name.startswith("representation_decoder.transformer.out_block.")
            or module_name in {
                "representation_decoder.transformer.msg_head",
                "action_head",
            }
        )
    if preset == "all_transformer":
        return (
            module_name.startswith("representation_encoder.transformer.")
            or module_name.startswith("representation_decoder.transformer.h.")
            or module_name.startswith("representation_decoder.transformer.out_block.")
        ) and (".attn." in module_name or ".mlp." in module_name)
    raise ValueError(f"Unsupported LoRA target preset: {preset}")


def _get_child(parent, child_name):
    if isinstance(parent, nn.ModuleList):
        return parent[int(child_name)]
    if isinstance(parent, nn.ModuleDict):
        return parent[child_name]
    return getattr(parent, child_name)


def _set_child(parent, child_name, child):
    if isinstance(parent, nn.ModuleList):
        parent[int(child_name)] = child
    elif isinstance(parent, nn.ModuleDict):
        parent[child_name] = child
    else:
        setattr(parent, child_name, child)


def _replace_module(model, module_name, replacement):
    parent = model
    parts = module_name.split(".")
    for part in parts[:-1]:
        parent = _get_child(parent, part)
    _set_child(parent, parts[-1], replacement)


def apply_lora_adapters(model, *, enabled, rank, alpha, dropout, target_preset):
    """Apply LoRA adapters to selected Linear layers and freeze base weights."""
    settings = validate_lora_config(enabled, rank, alpha, dropout, target_preset)
    if not settings["lora_enabled"]:
        return {
            **settings,
            "lora_wrapped_module_names": [],
            "lora_adapter_param_count": 0,
            "lora_wrapped_module_count": 0,
        }

    _set_all_trainable(model, False)
    wrapped_names = []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and _lora_matches_preset(name, settings["lora_target_preset"]):
            _replace_module(
                model,
                name,
                LoRALinear(module, settings["lora_rank"], settings["lora_alpha"], settings["lora_dropout"]),
            )
            wrapped_names.append(name)

    if not wrapped_names:
        raise ValueError(f"LoRA target preset {settings['lora_target_preset']!r} matched no Linear modules")

    adapter_param_count = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if ".lora_a." in name or ".lora_b." in name
    )
    summary = get_parameter_trainability_summary(model)
    summary.update(settings)
    summary.update(
        {
            "lora_wrapped_module_names": wrapped_names,
            "lora_adapter_param_count": adapter_param_count,
            "lora_wrapped_module_count": len(wrapped_names),
        }
    )
    return summary


def summarize_existing_lora_adapters(model, *, enabled, rank, alpha, dropout, target_preset):
    """Restore adapter-only trainability and summarize an already LoRA-wrapped model."""
    settings = validate_lora_config(enabled, rank, alpha, dropout, target_preset)
    wrapped_names = []
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            wrapped_names.append(name)
    if not wrapped_names:
        raise ValueError("No existing LoRA adapters found to summarize")

    _set_all_trainable(model, False)
    for name, parameter in model.named_parameters():
        if ".lora_a." in name or ".lora_b." in name:
            parameter.requires_grad_(True)

    adapter_param_count = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if ".lora_a." in name or ".lora_b." in name
    )
    summary = get_parameter_trainability_summary(model)
    summary.update(settings)
    summary.update(
        {
            "lora_wrapped_module_names": wrapped_names,
            "lora_adapter_param_count": adapter_param_count,
            "lora_wrapped_module_count": len(wrapped_names),
        }
    )
    return summary


def lora_merged_state_dict(model):
    """Return a plain LC-MAPF state dict with LoRA deltas merged into base weights."""
    lora_modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    }
    if not lora_modules:
        return model.state_dict()

    state = model.state_dict()
    merged = {}
    for key, value in state.items():
        if any(
            key.startswith(f"{module_name}.")
            for module_name in lora_modules
        ):
            continue
        merged[key] = value

    for name, module in lora_modules.items():
        merged[f"{name}.weight"] = module.merged_weight().detach().clone()
        bias = module.merged_bias()
        if bias is not None:
            merged[f"{name}.bias"] = bias.detach().clone()
    return merged


def action_kl_loss(
    student_logits,
    teacher_logits,
    target_actions=None,
    *,
    temperature=1.0,
    mask_invalid_targets=True,
):
    """KL(active policy ‖ adapted policy) over valid final action logits."""
    if temperature <= 0:
        raise ValueError(f"KL temperature must be positive, got {temperature}")

    if mask_invalid_targets and target_actions is not None:
        valid_mask = target_actions.reshape(-1) != -1
        if not torch.any(valid_mask):
            return student_logits.new_zeros(())
        student_logits = student_logits[valid_mask]
        teacher_logits = teacher_logits[valid_mask]

    scaled_student = student_logits / temperature
    scaled_teacher = teacher_logits / temperature
    return (
        F.kl_div(
            F.log_softmax(scaled_student, dim=-1),
            F.softmax(scaled_teacher, dim=-1),
            reduction="batchmean",
        )
        * temperature
        * temperature
    )
