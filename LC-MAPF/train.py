import multiprocessing
from pathlib import Path

# Ensure the 'spawn' start method is used
multiprocessing.set_start_method("spawn", force=True)


from lc_mapf.model import LCMAPF, Config
from lc_mapf.training_regularization import (
    action_kl_loss,
    apply_freeze_policy,
    apply_lora_adapters,
    checkpoint_lora_metadata,
    checkpoint_uses_unmerged_lora_state,
    load_teacher_model,
    lora_merged_state_dict,
    summarize_existing_lora_adapters,
    validate_lora_config,
    validate_optimizer_state_resume_compatibility,
)
from loguru import logger
from dataset.aggregated_data_loader import AggregatedMapfArrowDataset
import math
import os
import time
from contextlib import nullcontext
import torch
import torch.distributed as dist
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

from torch.utils.tensorboard import SummaryWriter

# -----------------------------------------------------------------------------
train_dir = "train_dir"
exp_dir_name = "trial2"
# exp_dir = Path(train_dir) / exp_dir_name

eval_interval = 500
ckpt_every_n_eval = 10
log_interval = 1
eval_iters = 40
always_save_checkpoint = True  # if True, always save a checkpoint after each eval
init_from = "scratch"  # 'scratch' or 'resume'
resume_ckpt = ""  # path to checkpoint when init_from='resume'; if empty, use exp_dir/ckpt.pt
finetune_steps = 1000  # when resuming: train for this many more steps (max_iters = iter_num + finetune_steps)

gradient_accumulation_steps = 16  # used to simulate larger batch sizes
batch_size = 8  # if gradient_accumulation_steps > 1, this is the micro-batch size
block_size = 256
# model
n_encoder_layer = 2
n_decoder_layer = 2

n_head = 2
n_embd = 80
latent_embd = 40
latent_tok_n = 32
action_msg_feats = 80

empty_connection_code = -1
n_comm_rounds = 2

field_of_view_size = 11*11
agent_info_size = 10
max_num_neighbors = 13

dropout = 0.0  # for pretraining 0 is good, for finetuning try 0.1+
bias = False  # do we use bias inside LayerNorm and Linear layers?
# adamw optimizer
learning_rate = 6e-4  # max learning rate
reset_optimizer_state = False  # if True, resume model weights but initialize a fresh optimizer
kl_weight = 0.0  # teacher KL regularization weight; 0 disables KL
kl_temperature = 1.0  # temperature for teacher KL regularization
kl_teacher_ckpt = ""  # optional teacher checkpoint path; defaults to resume_ckpt when KL is enabled
kl_mask_invalid_targets = True  # apply KL only where CE target is valid
freeze_policy = "none"  # none, encoder, encoder_decoder_blocks, or heads_only
lora_enabled = False  # train low-rank adapters instead of full Linear weights
lora_rank = 4
lora_alpha = 8.0
lora_dropout = 0.0
lora_target_preset = "decoder_action"  # decoder_action, all_transformer, or heads_only
lora_merge_on_save = True  # save plain LC-MAPF checkpoints for benchmark/inference
max_iters = 30000  # total number of training iterations
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0  # clip gradients at this value, or disable if == 0.0
# learning rate decay settings
decay_lr = True  # whether to decay the learning rate
warmup_iters = 2000  # how many steps to warm up for
lr_decay_iters = 30000  # should be ~= max_iters per Chinchilla
min_lr = 6e-5  # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
# DDP settings
backend = "nccl"  # 'nccl', 'gloo', etc.
# system
device = ("cuda")  # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks
state_size = 32

home_dir = str(Path.home())

train_data_files = [
    '../data/mazes',
    '../data/house',
    '../data/random',
    '../data/candidate',
]
# mazes_size = batch_size * 6 // 10
# house_size = batch_size * 2 // 10
# batch_sizes = [mazes_size, batch_size - mazes_size - house_size, house_size]
batch_sizes = [19, 6, 6, 1]
# batch_sizes = [5]

enforce_total_batch_size = 32

logger.info(f"{train_data_files=}, {batch_sizes=}")

if 'cuda' in device and not torch.cuda.is_available():
    device = 'cpu'
    logger.warning(f'Cuda is not available, switching to {device}')

dtype = (
    "bfloat16"
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    else "float16"
)  # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
compile = False  # use PyTorch 2.0 to compile the model to be faster
# -----------------------------------------------------------------------------

config_keys = [
    k
    for k, v in globals().items()
    if not k.startswith("_") and isinstance(v, (int, float, bool, str))
]
exec(open("lc_mapf/configurator.py").read())  # overrides from command line or config file

# various inits, derived attributes, I/O setup
ddp = int(os.environ.get("RANK", -1)) != -1  # is this a ddp run?
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ["RANK"])
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    ddp_world_size = int(os.environ["WORLD_SIZE"])
    device = f"cuda:{ddp_local_rank}"
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0  # this process will do logging, checkpointing etc.
    seed_offset = ddp_rank  # each process gets a different seed
    # world_size number of processes will be training simultaneously, so we can scale
    # down the desired gradient accumulation iterations per process proportionally
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    # if not ddp, we are running on a single gpu, and one process
    master_process = True
    seed_offset = 0
    ddp_world_size = 1

# Adaptive batch_size: dynamically allocate batch size for best_dataset and mazes to maintain a total of 32
if isinstance(batch_sizes, (list, tuple)):
    import glob as _glob
    import math as _math
    
    # Check if we have dynamic batches (represented by -1)
    if -1 in batch_sizes:
        _best_dataset_idx = batch_sizes.index(-1)
        _best_folder = os.path.expandvars(os.path.expanduser(train_data_files[_best_dataset_idx]))
        _arrow_files = _glob.glob(os.path.join(_best_folder, '*.arrow'))
        
        _total_samples = 0
        try:
            import pyarrow as pa
            for _f in _arrow_files:
                try:
                    with pa.memory_map(_f) as source:
                        table = pa.ipc.open_file(source).read_all()
                        _total_samples += table.num_rows
                except Exception as e:
                    logger.warning(f"Could not read mapping of {_f}: {e}")
        except ImportError:
            logger.warning("pyarrow not available to apply exact dataset sizing; falling back to 0")

        # Cap best_dataset batch size at max 8
        # The user's accumulated dataset grows by ~81,920 samples (10 files * 8192) per generation.
        # So we allocate a batch_size of 1 for every 81,920 samples.
        if _total_samples == 0:
            _auto_bs = 0
        else:
            _auto_bs = min(8, max(1, _math.ceil(_total_samples / 81920.0)))
            
        batch_sizes[_best_dataset_idx] = _auto_bs
        logger.info(f"Adaptive batch_size for '{_best_folder}': {_total_samples:,} samples -> batch_size={_auto_bs}")
        
    # Ensure total batch size is exactly `enforce_total_batch_size` by adjusting the first dataset (mazes)
    # The default batch sizes are [mazes, house, random, custom, best_dataset]
    _current_sum = sum(batch_sizes)
    if enforce_total_batch_size > 0 and _current_sum != enforce_total_batch_size:
        _diff = enforce_total_batch_size - _current_sum
        # Assuming index 0 is mazes dataset, adjust it
        batch_sizes[0] = max(1, batch_sizes[0] + _diff)
        logger.info(f"Adjusted mazes batch size to {batch_sizes[0]} to keep total batch size at {enforce_total_batch_size}. Final batch_sizes: {batch_sizes}")

if kl_weight < 0:
    raise ValueError(f"kl_weight must be non-negative, got {kl_weight}")
if kl_temperature <= 0:
    raise ValueError(f"kl_temperature must be positive, got {kl_temperature}")
lora_settings = validate_lora_config(lora_enabled, lora_rank, lora_alpha, lora_dropout, lora_target_preset)
lora_target_preset = lora_settings["lora_target_preset"]
lora_rank = lora_settings["lora_rank"]
lora_alpha = lora_settings["lora_alpha"]
lora_dropout = lora_settings["lora_dropout"]
if lora_enabled and freeze_policy != "none":
    raise ValueError("lora_enabled=true is incompatible with freeze_policy != none in v1")

config = {k: globals()[k] for k in config_keys}  # will be useful for logging
current_train_index = 0
current_valid_index = 0

exp_dir = Path(train_dir) / exp_dir_name

train_data = AggregatedMapfArrowDataset(train_data_files, device=device, batch_sizes=batch_sizes)

# train_data = MapfArrowDataset(train_data_file, device=device, batch_size=batch_size // state_size)
# val_data = MapfArrowDataset(valid_data_file, device=device, batch_size=batch_size // state_size)

# train_data = AggregatedMapfArrowDataset(train_data_files, device=device, batch_sizes=[batch_size * 9 // 10, batch_size - batch_size * 9 // 10])
train_data_iter = iter(train_data)

def calculate_epochs(max_iters, dataset_size, batch_size, gradient_accumulation_steps=1):
    # Effective batch size considering gradient accumulation
    effective_batch_size = batch_size * gradient_accumulation_steps
    steps_per_epoch = dataset_size // effective_batch_size
    num_epochs = max_iters / steps_per_epoch

    return num_epochs


def human_readable_size(size):
    for unit in ["pairs", "K pairs", "M pairs", "B pairs"]:
        if size < 1000:
            return f"{size:.2f} {unit}"
        size /= 1000
    return f"{size:.2f} B pairs"


logger.info(f"Train set size: {human_readable_size(train_data.get_full_dataset_size())}")
# logger.info(f"Validation set size: {human_readable_size(val_data.get_full_dataset_size())}")

num_epochs = calculate_epochs(max_iters, train_data.get_full_dataset_size(), batch_size, gradient_accumulation_steps * ddp_world_size)

logger.info(f"Number of training epochs: {num_epochs:.2f}")
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
logger.info(f"tokens per iteration will be: {tokens_per_iter:,}")

if master_process:
    if exp_dir.exists() and init_from == "scratch":
        # Create a new exp_dir with an incremented suffix
        i = 1
        while (Path(train_dir) / f"{exp_dir_name}_{str(i).zfill(2)}").exists():
            i += 1
        exp_dir = Path(train_dir) / f"{exp_dir_name}_{str(i).zfill(2)}"
        logger.warning(f"Existing experiment directory found. Starting fresh in new directory: {exp_dir}")


    os.makedirs(exp_dir, exist_ok=True)

    log_file = exp_dir / "log.txt"
    logger.add(log_file, rotation="100 MB", enqueue=True)

    tb_logdir = exp_dir / "tb"
    tb_logdir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_logdir))


torch.manual_seed(1337 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True  # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True  # allow tf32 on cudnn
device_type = "cuda" if "cuda" in device else "cpu"  # for later use in torch.autocast
# note: float16 data type will automatically use a GradScaler
ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[dtype]
ctx = (
    nullcontext()
    if device_type == "cpu"
    else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
)


empty_token_code = 66
meta_vocab_size = 67


def get_batch(data):
    observations, actions, agent_chat_ids = next(data)

    return observations.to(torch.int), agent_chat_ids.to(torch.int), actions.to(torch.long)

# init these up here, can override if init_from='resume' (i.e. from a checkpoint)
iter_num = 0
best_val_loss = 1e9
resolved_resume_ckpt = ""


# model init
model_args = dict(
    n_encoder_layer = n_encoder_layer,
    n_decoder_layer = n_decoder_layer,
    n_head=n_head,
    n_embd=n_embd,
    block_size=block_size,
    bias=bias,
    vocab_size=None,
    dropout=dropout,

    action_msg_feats = action_msg_feats,
    empty_connection_code = empty_connection_code,
    n_comm_rounds = n_comm_rounds,
    latent_embd = latent_embd,
    latent_tok_n = latent_tok_n,
    field_of_view_size = field_of_view_size,
    agent_info_size = agent_info_size,
    max_num_neighbors = max_num_neighbors,
    empty_token_code=empty_token_code,
)  # start with model_args from command line
if init_from == "scratch":
    # init a new model from scratch
    logger.info("Initializing a new model from scratch")
    model_args["vocab_size"] = meta_vocab_size
    conf = Config(**model_args)
    model = LCMAPF(conf)
elif init_from == "resume":
    ckpt_path = resume_ckpt if resume_ckpt else os.path.join(exp_dir, "ckpt.pt")
    resolved_resume_ckpt = ckpt_path
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
    logger.info(f"Resuming training from {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint["model_args"]
    # force these config attributes to be equal otherwise we can't even resume training
    # the rest of the attributes (e.g. dropout) can stay as desired from command line
    for k in ["n_encoder_layer", "n_decoder_layer",
        "action_msg_feats", "empty_connection_code", "n_comm_rounds",
        "latent_embd", "latent_tok_n", "field_of_view_size",
        "agent_info_size", "max_num_neighbors", "empty_token_code",
        "n_head", "n_embd", "block_size", "bias",
        "vocab_size"]:
        model_args[k] = checkpoint_model_args[k]
    # create the model
    conf = Config(**model_args)
    model = LCMAPF(conf)
    if checkpoint_uses_unmerged_lora_state(checkpoint):
        checkpoint_lora = checkpoint_lora_metadata(checkpoint)
        if not lora_enabled:
            raise ValueError(
                "Checkpoint contains unmerged LoRA adapter weights; resume with --lora_enabled=1 "
                "or use a merged checkpoint."
            )
        lora_rank = checkpoint_lora["lora_rank"]
        lora_alpha = checkpoint_lora["lora_alpha"]
        lora_dropout = checkpoint_lora["lora_dropout"]
        lora_target_preset = checkpoint_lora["lora_target_preset"]
        apply_lora_adapters(
            model,
            enabled=True,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            target_preset=lora_target_preset,
        )
    state_dict = checkpoint["model"]
    # fix the keys of the state dictionary :(
    # honestly no idea how checkpoints sometimes get this prefix, have to debug more
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint["iter_num"]
    best_val_loss = checkpoint["best_val_loss"]
    max_iters = iter_num + finetune_steps
    lr_decay_iters = max_iters  # so LR schedule runs to end of finetune
    logger.info(f"Resuming at iter {iter_num}, will train to {max_iters} ({finetune_steps} finetune steps)")

freeze_summary = apply_freeze_policy(model, freeze_policy)
trainability_summary = freeze_summary
if lora_enabled:
    if not any(".lora_a." in name or ".lora_b." in name for name, _ in model.named_parameters()):
        lora_summary = apply_lora_adapters(
            model,
            enabled=lora_enabled,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            target_preset=lora_target_preset,
        )
    else:
        lora_summary = summarize_existing_lora_adapters(
            model,
            enabled=lora_enabled,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            target_preset=lora_target_preset,
        )
    trainability_summary = {**lora_summary, "freeze_policy": freeze_summary["freeze_policy"]}
else:
    trainability_summary.update(
        {
            "lora_enabled": False,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "lora_target_preset": lora_target_preset,
            "lora_wrapped_module_names": [],
            "lora_adapter_param_count": 0,
            "lora_wrapped_module_count": 0,
        }
    )
config.update(trainability_summary)
logger.info(
    f"Freeze policy: {trainability_summary['freeze_policy']} "
    f"({trainability_summary['trainable_param_count']:,} / "
    f"{trainability_summary['total_param_count']:,} trainable parameters)"
)
if lora_enabled:
    logger.info(
        f"LoRA enabled: preset={lora_target_preset}, rank={lora_rank}, "
        f"alpha={lora_alpha}, dropout={lora_dropout}, "
        f"merge_on_save={lora_merge_on_save}, "
        f"wrapped={trainability_summary['lora_wrapped_module_count']}, "
        f"adapter_params={trainability_summary['lora_adapter_param_count']:,}"
    )
    logger.info("LoRA wrapped modules: %s" % ", ".join(trainability_summary["lora_wrapped_module_names"]))
logger.info("number of parameters: %.2fM" % (model.get_num_params() / 1e6,))
logger.info("trainable parameters: %.2fM" % (trainability_summary["trainable_param_count"] / 1e6,))
logger.info("trainable parameter names: %s" % ", ".join(trainability_summary["trainable_parameter_names"]))


model.to(device)

teacher_model = None
resolved_kl_teacher_ckpt = ""
if kl_weight > 0.0:
    resolved_kl_teacher_ckpt = kl_teacher_ckpt or resolved_resume_ckpt or resume_ckpt
    if not resolved_kl_teacher_ckpt:
        raise ValueError("kl_teacher_ckpt must be set when kl_weight > 0 and no resume checkpoint was resolved")
    logger.info(
        f"Loading KL teacher from {resolved_kl_teacher_ckpt} "
        f"with weight={kl_weight}, temperature={kl_temperature}, "
        f"mask_invalid_targets={kl_mask_invalid_targets}"
    )
    teacher_model = load_teacher_model(resolved_kl_teacher_ckpt, device)
elif kl_teacher_ckpt:
    logger.warning("kl_teacher_ckpt is set but kl_weight=0; teacher checkpoint will not be loaded")
config["resolved_kl_teacher_ckpt"] = resolved_kl_teacher_ckpt

# initialize a GradScaler. If enabled=False scaler is a no-op
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == "float16"))

# optimizer
if init_from == "resume" and not reset_optimizer_state:
    validate_optimizer_state_resume_compatibility(
        checkpoint,
        trainability_summary["freeze_policy"],
        lora_enabled=lora_enabled,
    )
optimizer = model.configure_optimizers(
    weight_decay, learning_rate, (beta1, beta2), device_type
)
if init_from == "resume" and not reset_optimizer_state:
    optimizer.load_state_dict(checkpoint["optimizer"])
elif init_from == "resume" and reset_optimizer_state:
    logger.info("Resetting optimizer state instead of loading optimizer state from checkpoint")
checkpoint = None  # free up memory

if compile and 'cuda' in device:
    logger.info("compiling the model... (takes a ~minute)")
    unoptimized_model = model
    try:
        model = torch.compile(model)
    except AttributeError:
        logger.warning('torch compile(model) requires PyTorch >= 2.0')

# wrap model into DDP container
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])


# helps estimate an arbitrarily accurate loss over either split using many batches
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", ]:
    # for split in ["train", "val"]:
        losses = torch.zeros(eval_iters, device=device)
        ce_losses = torch.zeros(eval_iters, device=device)
        kl_losses = torch.zeros(eval_iters, device=device)
        for k in range(eval_iters):
            if split == "train":
                X, Y, Z = get_batch(train_data_iter)
            else:
                raise KeyError
            with ctx:
                logits, ce_loss = model(X, Y, Z)
                kl_loss = torch.zeros((), device=device)
                if teacher_model is not None:
                    teacher_logits, _ = teacher_model(X, Y)
                    kl_loss = action_kl_loss(
                        logits,
                        teacher_logits,
                        Z,
                        temperature=kl_temperature,
                        mask_invalid_targets=kl_mask_invalid_targets,
                    )
                loss = ce_loss + kl_weight * kl_loss
            losses[k] = loss.detach()
            ce_losses[k] = ce_loss.detach()
            kl_losses[k] = kl_loss.detach()
        means = {
            split: losses.mean(),
            f"{split}_ce": ce_losses.mean(),
            f"{split}_kl": kl_losses.mean(),
        }
        if ddp:
            for mean_loss in means.values():
                dist.all_reduce(mean_loss, op=dist.ReduceOp.SUM)
                mean_loss /= ddp_world_size
        out.update({key: value.item() for key, value in means.items()})
    model.train()
    return out


# learning rate decay scheduler (cosine with warmup)
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    # 2) if it > lr_decay_iters, return min learning rate
    if it > lr_decay_iters:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff ranges 0..1
    return min_lr + coeff * (learning_rate - min_lr)



# training loop
X, Y, Z = get_batch(train_data_iter)  # fetch the very first batch
t0 = time.time()
local_iter_num = 0  # number of iterations in the lifetime of this process
raw_model = model.module if ddp else model  # unwrap DDP container if needed
running_mfu = -1.0
while True:

    # determine and set the learning rate for this iteration
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    # evaluate the loss on train/val sets and write checkpoints
    if iter_num % eval_interval == 0:
        losses = estimate_loss()
        if master_process:
            logger.info(
                f"step {iter_num}: train loss {losses['train']:.4f}, "
                f"ce {losses['train_ce']:.4f}, kl {losses['train_kl']:.4f}"
            )

            writer.add_scalar("Loss/train", losses["train"], iter_num)
            writer.add_scalar("Loss/train_ce", losses["train_ce"], iter_num)
            writer.add_scalar("Loss/train_kl", losses["train_kl"], iter_num)
            writer.add_scalar("Learning Rate", lr, iter_num)

            if always_save_checkpoint:
                if iter_num > 0 and (iter_num // eval_interval % ckpt_every_n_eval == 0):
                    checkpoint_model_format = "plain"
                    checkpoint_optimizer_format = "plain"
                    if lora_enabled and lora_merge_on_save:
                        checkpoint_model = lora_merged_state_dict(raw_model)
                        checkpoint_optimizer = None
                        checkpoint_model_format = "lora_merged_plain"
                        checkpoint_optimizer_format = "reset_required"
                    else:
                        checkpoint_model = raw_model.state_dict()
                        checkpoint_optimizer = optimizer.state_dict()
                        if lora_enabled:
                            checkpoint_model_format = "lora_unmerged"
                            checkpoint_optimizer_format = "lora_adapter"
                    config["checkpoint_model_format"] = checkpoint_model_format
                    config["checkpoint_optimizer_format"] = checkpoint_optimizer_format
                    checkpoint = {
                        "model": checkpoint_model,
                        "optimizer": checkpoint_optimizer,
                        "model_args": model_args,
                        "iter_num": iter_num,
                        "best_val_loss": best_val_loss,
                        "config": config,
                    }
                    logger.info(f"saving checkpoint to {exp_dir}")
                    torch.save(checkpoint, os.path.join(exp_dir, f"ckpt_{iter_num}.pt"))

    # forward backward update, with optional gradient accumulation to simulate larger batch size
    # and using the GradScaler if data type is float16
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            # in DDP training we only need to sync gradients at the last micro step.
            # the official way to do this is with model.no_sync() context manager, but
            # I really dislike that this bloats the code and forces us to repeat code
            # looking at the source of that context manager, it just toggles this variable
            model.require_backward_grad_sync = (
                    micro_step == gradient_accumulation_steps - 1
            )
        with ctx:
            logits, ce_loss = model(X, Y, Z)
          #  import pdb REMOVE
          #  pdb.set_trace()
            kl_loss = torch.zeros((), device=device)
            if teacher_model is not None:
                with torch.no_grad():
                    teacher_logits, _ = teacher_model(X, Y)
                kl_loss = action_kl_loss(
                    logits,
                    teacher_logits,
                    Z,
                    temperature=kl_temperature,
                    mask_invalid_targets=kl_mask_invalid_targets,
                )
            total_loss = ce_loss + kl_weight * kl_loss
            loss = (
                    total_loss / gradient_accumulation_steps
            )  # scale the loss to account for gradient accumulation
        # immediately async prefetch next batch while model is doing the forward pass on the GPU
        X, Y, Z = get_batch(train_data_iter)
        # backward pass, with gradient scaling if training in fp16
        scaler.scale(loss).backward()
    # clip the gradient
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # step the optimizer and scaler if training in fp16
    scaler.step(optimizer)
    scaler.update()
    # flush the gradients as soon as we can, no need for this memory anymore
    optimizer.zero_grad(set_to_none=True)

    # timing and logging
    t1 = time.monotonic()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        # get loss as float. note: this is a CPU-GPU sync point
        # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
        lossf = total_loss.item()
        cef = ce_loss.item()
        klf = kl_loss.item()
        # if local_iter_num >= 5:  # let the training loop settle a bit
        #     mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
        #     running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu

        logger.info(
            f"iter {iter_num}: loss {lossf:.4f}, ce {cef:.4f}, kl {klf:.4f}, "
            f"time {dt * 1000:.2f}ms,  {iter_num} / {max_iters}"
        )
        for progress_line in train_data.get_progress_info():
            logger.info(f"  {progress_line}")
        writer.add_scalar("Loss/step", lossf, iter_num)
        writer.add_scalar("Loss/ce_step", cef, iter_num)
        writer.add_scalar("Loss/kl_step", klf, iter_num)

    iter_num += 1
    local_iter_num += 1

    # termination conditions
    if iter_num > max_iters:
        break

if master_process:
    writer.close()

if ddp:
    destroy_process_group()
