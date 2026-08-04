# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *

# ============================================================
# DDP / generic utilities
# ============================================================

def ddp_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if ddp_is_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if ddp_is_initialized() else 1


def get_local_rank() -> int:
    try:
        return int(os.environ.get("LOCAL_RANK", "0"))
    except Exception:
        return 0


def is_main_process() -> bool:
    return get_rank() == 0


def ddp_print(*args, **kwargs) -> None:
    if is_main_process():
        print(*args, **kwargs)


def ddp_max_float(x: float, device: str) -> float:
    if not ddp_is_initialized():
        return float(x)
    dev = "cpu" if (device is None or str(device).startswith("cpu")) else str(device)
    t = torch.tensor([float(x)], device=dev, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def unwrap_ddp(m: nn.Module) -> nn.Module:
    return m.module if isinstance(m, DDP) else m


def strip_module_prefix(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not isinstance(state, dict) or len(state) == 0:
        return state
    out = state
    changed = True
    while changed:
        changed = False
        if any(str(k).startswith("module.") for k in out.keys()):
            out = {str(k).replace("module.", "", 1): v for k, v in out.items()}
            changed = True
        if any(str(k).startswith("_orig_mod.") for k in out.keys()):
            out = {str(k).replace("_orig_mod.", "", 1): v for k, v in out.items()}
            changed = True
    return out


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_mean(xs: Sequence[float]) -> float:
    vals = [float(x) for x in xs if np.isfinite(float(x))]
    return float(np.mean(vals)) if vals else float("nan")


def _safe_makedirs(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def _to_posix(path: str) -> str:
    return os.path.abspath(str(path)).replace("\\", "/")


def is_under_root(path: str, root: Optional[str]) -> bool:
    if root is None or str(root).strip() == "":
        return False
    p = _to_posix(path)
    r = _to_posix(root).rstrip("/")
    return p == r or p.startswith(r + "/")


def parse_csv(text: str) -> List[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def parse_behavior_names(text: str, beh_channels: int) -> List[str]:
    names = parse_csv(text)
    if not names:
        return [f"behavior_{i}" for i in range(int(beh_channels))]
    if len(names) != int(beh_channels):
        raise ValueError(f"Expected {beh_channels} behavior names, got {len(names)}: {names}")
    return names


def resolve_amp_dtype(name: str) -> torch.dtype:
    name = str(name).lower().strip()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    if name in ("fp32", "float32", "none", "off"):
        return torch.float32
    raise ValueError(f"Unknown amp dtype: {name}")



__all__ = [name for name in globals() if not name.startswith('__')]
