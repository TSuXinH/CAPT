# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *

# =========================
# Acceleration helpers
# =========================

def resolve_amp_dtype(dtype_name: str) -> torch.dtype:
    name = str(dtype_name).lower().strip()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    if name in ("fp32", "float32", "none", "off"):
        return torch.float32
    raise ValueError(f"Unsupported --amp_dtype={dtype_name}. Use bf16, fp16, or fp32.")


def get_amp_settings(device: str, amp_flag: int, dtype_name: str) -> Tuple[bool, torch.dtype]:
    amp_dtype = resolve_amp_dtype(dtype_name)
    amp_enabled = bool(amp_flag) and str(device).startswith("cuda") and amp_dtype in (torch.float16, torch.bfloat16)
    if amp_enabled and amp_dtype == torch.bfloat16 and hasattr(torch.cuda, "is_bf16_supported"):
        try:
            if not torch.cuda.is_bf16_supported():
                print("[Warn] bf16 AMP is not supported on this CUDA device; falling back to fp16 AMP.")
                amp_dtype = torch.float16
        except Exception:
            pass
    return amp_enabled, amp_dtype


def amp_autocast(device: str, enabled: bool, dtype: torch.dtype):
    use_amp = bool(enabled) and str(device).startswith("cuda") and dtype in (torch.float16, torch.bfloat16)
    if not use_amp:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    return torch.cuda.amp.autocast(dtype=dtype)


def create_grad_scaler(device: str, amp_enabled: bool, amp_dtype: torch.dtype):
    # bf16 has a much wider exponent range and normally does not need loss scaling.
    use_scaler = bool(amp_enabled) and str(device).startswith("cuda") and amp_dtype == torch.float16
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=use_scaler)
        except TypeError:
            return torch.amp.GradScaler(enabled=use_scaler)
    return torch.cuda.amp.GradScaler(enabled=use_scaler)


def scaler_enabled(scaler: Optional[Any]) -> bool:
    return scaler is not None and bool(getattr(scaler, "is_enabled", lambda: False)())


def backward_maybe_scaled(loss: torch.Tensor, scaler: Optional[Any]) -> None:
    if scaler_enabled(scaler):
        scaler.scale(loss).backward()
    else:
        loss.backward()


def optimizer_step_maybe_scaled(
    optimizer: torch.optim.Optimizer,
    scaler: Optional[Any],
    model: nn.Module,
    grad_clip: float,
) -> bool:
    """Step optimizer and return whether the optimizer step actually ran.

    With fp16 GradScaler, scaler.step(optimizer) can skip the optimizer update
    when inf/nan gradients are found. In that case we should not advance the
    learning-rate scheduler, otherwise the LR schedule drifts relative to real
    optimizer updates. For bf16 or fp32 this always returns True.
    """
    if scaler_enabled(scaler):
        scaler.unscale_(optimizer)
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    if scaler_enabled(scaler):
        scale_before = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        scale_after = float(scaler.get_scale())
        return scale_after >= scale_before
    optimizer.step()
    return True


def to_device_tensor(x: torch.Tensor, device: str) -> torch.Tensor:
    return x.to(device, non_blocking=str(device).startswith("cuda"))


def configure_sdp_kernels(args: argparse.Namespace) -> None:
    # SDPA selects among flash, memory-efficient, and math kernels at runtime.
    # These switches only enable/disable candidates; they do not guarantee that
    # every shape/dtype will use flash attention.
    if not torch.cuda.is_available():
        return
    cuda_backend = getattr(torch.backends, "cuda", None)
    if cuda_backend is None:
        return
    settings = [
        ("enable_flash_sdp", bool(getattr(args, "enable_flash_sdp", 1))),
        ("enable_mem_efficient_sdp", bool(getattr(args, "enable_mem_efficient_sdp", 1))),
        ("enable_math_sdp", bool(getattr(args, "enable_math_sdp", 1))),
    ]
    for fn_name, flag in settings:
        fn = getattr(cuda_backend, fn_name, None)
        if callable(fn):
            try:
                fn(flag)
            except Exception as exc:
                if is_main_process():
                    print(f"[Warn] {fn_name}({flag}) failed: {exc}")



# =========================
# Generic utils
# =========================

def set_seed(seed: int = 1337) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def maybe_strip_module_prefix(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = sd
    if any(k.startswith("module.") for k in out.keys()):
        out = {k.replace("module.", "", 1): v for k, v in out.items()}
    if any(k.startswith("_orig_mod.") for k in out.keys()):
        out = {k.replace("_orig_mod.", "", 1): v for k, v in out.items()}
    return out


def unwrap_model(m: nn.Module) -> nn.Module:
    x = m
    if hasattr(x, "module"):
        x = x.module
    if hasattr(x, "_orig_mod"):
        x = x._orig_mod
    return x


def _stable_int_hash(s: str) -> int:
    h = hashlib.md5(s.encode("utf-8")).hexdigest()
    return int(h[:8], 16)


# =========================
# DDP utils
# =========================

def _dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if _dist_avail_and_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if _dist_avail_and_initialized() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def get_local_rank() -> int:
    try:
        return int(os.environ.get("LOCAL_RANK", "0"))
    except Exception:
        return 0


def setup_for_distributed(is_master: bool):
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def ddp_barrier() -> None:
    if not _dist_avail_and_initialized():
        return
    try:
        if torch.cuda.is_available():
            dist.barrier(device_ids=[get_local_rank()])
        else:
            dist.barrier()
    except TypeError:
        dist.barrier()


def ddp_cleanup():
    if _dist_avail_and_initialized():
        try:
            ddp_barrier()
        except Exception:
            pass
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def ddp_setup(device_preference: str = "cuda", timeout_min: int = 120) -> Tuple[bool, str]:
    if os.environ.get("RANK") is None or os.environ.get("WORLD_SIZE") is None:
        setup_for_distributed(True)
        return False, device_preference
    if device_preference == "cpu":
        raise RuntimeError("This DDP script expects CUDA when launched with torchrun.")
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = get_local_rank()
    torch.cuda.set_device(local_rank)

    # Important: tell NCCL the rank -> GPU mapping explicitly.
    # Otherwise PyTorch may warn that the mapping is unknown and some collectives
    # can hang, especially around early barriers or first compiled backward.
    init_kwargs = dict(
        backend="nccl",
        init_method="env://",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=int(timeout_min)),
    )
    try:
        dist.init_process_group(**init_kwargs, device_id=torch.device(f"cuda:{local_rank}"))
    except TypeError:
        # Older PyTorch versions do not support device_id.
        dist.init_process_group(**init_kwargs)

    ddp_barrier()
    setup_for_distributed(rank == 0)
    atexit.register(ddp_cleanup)
    return True, f"cuda:{local_rank}"


class DistributedNoPadSampler(Sampler[int]):
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=False, seed=0):
        if num_replicas is None:
            num_replicas = get_world_size()
        if rank is None:
            rank = get_rank()
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        n = len(self.dataset)
        idx = np.arange(n)
        if self.shuffle:
            g = np.random.RandomState(self.seed + self.epoch)
            g.shuffle(idx)
        return iter(idx[self.rank:n:self.num_replicas].tolist())

    def __len__(self):
        n = len(self.dataset)
        return (n + self.num_replicas - 1 - self.rank) // self.num_replicas


def make_distributed_dataloader(dl: DataLoader, shuffle: bool, seed: int, pad: bool = True) -> DataLoader:
    if pad:
        sampler = DistributedSampler(
            dl.dataset,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=bool(shuffle),
            seed=int(seed),
            drop_last=False,
        )
    else:
        sampler = DistributedNoPadSampler(
            dl.dataset,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=bool(shuffle),
            seed=int(seed),
        )
    kwargs = dict(
        dataset=dl.dataset,
        batch_size=dl.batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=getattr(dl, "num_workers", 0),
        pin_memory=bool(getattr(dl, "pin_memory", False)),
        drop_last=bool(getattr(dl, "drop_last", False)),
        collate_fn=getattr(dl, "collate_fn", None),
    )
    if getattr(dl, "persistent_workers", False):
        kwargs["persistent_workers"] = True
    prefetch_factor = getattr(dl, "prefetch_factor", None)
    if prefetch_factor is not None and kwargs["num_workers"] > 0:
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(**kwargs)


# =========================
# Registry helpers
# =========================

def ddp_prepare_registry(canonical_registry: Optional[str], per_rank: bool = True):
    if not canonical_registry:
        return None, (lambda: None)
    canonical_registry = str(canonical_registry)
    if (not _dist_avail_and_initialized()) or (not per_rank):
        return canonical_registry, (lambda: None)
    rank = get_rank()
    per = canonical_registry + f".rank{rank}"
    os.makedirs(os.path.dirname(per) or ".", exist_ok=True)
    if not os.path.exists(per):
        if os.path.exists(canonical_registry):
            shutil.copy2(canonical_registry, per)
        else:
            with open(per, "w", encoding="utf-8") as f:
                json.dump({"paths": []}, f)
    def commit_back():
        if is_main_process():
            shutil.copy2(per, canonical_registry)
        if _dist_avail_and_initialized():
            ddp_barrier()
    return per, commit_back


def _get_registry_canonical_for_heldout(args) -> Optional[str]:
    p = getattr(args, "registry_json_heldout", None)
    if p is not None and str(p).strip() != "":
        return str(p)
    ckpt_dir = getattr(args, "out_dir", None)
    if ckpt_dir:
        return os.path.join(str(ckpt_dir), "registry_heldout.json")
    base = getattr(args, "registry_json", None)
    if base:
        return str(base) + ".heldout"
    return None


def _prepare_canonical_heldout_registry(args, heldout_registry: Optional[str]):
    if not heldout_registry:
        return
    base = getattr(args, "registry_json", None)
    def _do_copy():
        os.makedirs(os.path.dirname(heldout_registry) or ".", exist_ok=True)
        shutil.copy2(base, heldout_registry)
    if _dist_avail_and_initialized():
        if is_main_process():
            if (not os.path.exists(heldout_registry)) and base and os.path.exists(base):
                _do_copy()
        ddp_barrier()
    else:
        if (not os.path.exists(heldout_registry)) and base and os.path.exists(base):
            _do_copy()

__all__ = [name for name in globals() if not name.startswith('__')]
