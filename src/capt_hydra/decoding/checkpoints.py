# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.decoding.utils import *
from capt_hydra.data.behavior import *
from capt_hydra.decoding.heads import *
from capt_hydra.decoding.train_eval import *

# ============================================================
# Head checkpoint init/remap
# ============================================================

def load_head_ckpt(path: str) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "head" in ckpt:
        return ckpt
    return {"head": ckpt}


def _infer_n_neurons_from_npz(path: str) -> int:
    with np.load(path, allow_pickle=True) as z:
        for sp in ("train", "val", "test"):
            key = f"{sp}_padded_X"
            if key in z:
                arr = z[key]
                if arr.ndim != 3:
                    raise ValueError(f"{path}:{key} must be [B,N,T]")
                return int(arr.shape[1])
    raise ValueError(f"Could not infer neuron count from {path}")


def build_offsets_from_paths(paths: Sequence[str]) -> Tuple[List[int], List[int]]:
    offsets, ns = [], []
    off = 0
    for p in paths:
        n = _infer_n_neurons_from_npz(p)
        offsets.append(int(off))
        ns.append(int(n))
        off += int(n)
    return offsets, ns


def remap_head_B_from_base_to_global(
    head_state_base: Dict[str, torch.Tensor],
    base_registry_json: str,
    global_registry_json: str,
) -> torch.Tensor:
    if "B" not in head_state_base:
        raise KeyError("Head state missing B; cannot remap")
    B_base = head_state_base["B"]
    O, _Nbase, R = B_base.shape
    base_paths = load_registry_paths(base_registry_json)
    glob_paths = load_registry_paths(global_registry_json)
    base_offsets, base_ns = build_offsets_from_paths(base_paths)
    glob_offsets, glob_ns = build_offsets_from_paths(glob_paths)
    base_map = {_to_posix(p): (base_offsets[i], base_ns[i]) for i, p in enumerate(base_paths)}
    glob_map = {_to_posix(p): (glob_offsets[i], glob_ns[i]) for i, p in enumerate(glob_paths)}
    Nglob = int(sum(glob_ns))
    B_global = torch.randn((O, Nglob, R), dtype=B_base.dtype) * 0.02
    copied = 0
    for p_posix, (off_b, nb) in base_map.items():
        if p_posix not in glob_map:
            continue
        off_g, ng = glob_map[p_posix]
        if int(nb) != int(ng):
            raise ValueError(f"Neuron count mismatch for shared session: {p_posix} base={nb}, global={ng}")
        B_global[:, off_g:off_g + ng, :] = B_base[:, off_b:off_b + nb, :]
        copied += int(nb)
    ddp_print(f"[HeadRemap] copied {copied} base neurons into global B rows, N_global={Nglob}")
    return B_global


def load_head_state_robust(
    head: nn.Module,
    state: Dict[str, torch.Tensor],
    init_head_registry_json: str = "",
    global_registry_json: str = "",
) -> None:
    """Load a decoding head checkpoint without crashing on harmless shape drift.

    Normal case: strict load succeeds and the old behavior is unchanged.
    If it fails, only compatible tensors are loaded.  The neuron-specific B
    matrix can additionally be remapped from a base registry into the current
    global registry.  Any tensor whose shape still does not match is dropped
    and left at the current random/identity initialization.
    """
    state = strip_module_prefix(state)
    try:
        head.load_state_dict(state, strict=True)
        ddp_print("[HeadInit] strict load succeeded.")
        return
    except Exception as exc:
        ddp_print(f"[HeadInit] strict load failed; falling back to robust load. Reason: {exc}")

    cur = head.state_dict()
    work = {k: v.detach().clone() for k, v in state.items() if torch.is_tensor(v)}

    if "B" in work and "B" in cur and tuple(work["B"].shape) != tuple(cur["B"].shape):
        if str(init_head_registry_json).strip() and str(global_registry_json).strip():
            try:
                remapped_B = remap_head_B_from_base_to_global(work, init_head_registry_json, global_registry_json)
                work["B"] = remapped_B
            except Exception as exc:
                ddp_print(f"[HeadInit][WARN] B remap failed; B will be dropped if shape still mismatches. Reason: {exc}")
        else:
            ddp_print("[HeadInit][WARN] B shape mismatch and no registry remap provided; B may be dropped.")

    filtered: Dict[str, torch.Tensor] = {}
    dropped: List[Tuple[str, Tuple[int, ...], Optional[Tuple[int, ...]]]] = []
    for k, v in work.items():
        if k not in cur:
            dropped.append((k, tuple(v.shape), None))
            continue
        if tuple(v.shape) == tuple(cur[k].shape):
            filtered[k] = v
        else:
            dropped.append((k, tuple(v.shape), tuple(cur[k].shape)))

    missing, unexpected = head.load_state_dict(filtered, strict=False)
    if dropped:
        ddp_print("[HeadInit] dropped shape-mismatched/unexpected tensors:")
        for name, got, exp in dropped[:30]:
            ddp_print(f"  - {name}: ckpt={got}, current={exp}")
        if len(dropped) > 30:
            ddp_print(f"  ... {len(dropped) - 30} more")
    ddp_print(
        f"[HeadInit] robust load complete: loaded={len(filtered)} "
        f"missing={len(missing)} unexpected={len(unexpected)}"
    )

__all__ = [name for name in globals() if not name.startswith('__')]
