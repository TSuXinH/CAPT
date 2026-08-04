# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.decoding.utils import *
from capt_hydra.models.continuous_backbone import *
from capt_hydra.data.behavior import *
from capt_hydra.decoding.heads import *

# ============================================================
# Optional feature cache
# ============================================================

def _done_flag(cache_dir: str, tag: str, rank: int) -> str:
    return os.path.join(cache_dir, tag, f"DONE_rank{rank}.txt")


def cache_is_done(cache_dir: str, tag: str, rank: int) -> bool:
    return os.path.exists(_done_flag(cache_dir, tag, rank))


def mark_cache_done(cache_dir: str, tag: str, rank: int) -> None:
    _safe_makedirs(os.path.join(cache_dir, tag))
    with open(_done_flag(cache_dir, tag, rank), "w", encoding="utf-8") as f:
        f.write("ok\n")


def list_cache_files(cache_dir: str, tag: str, rank: int) -> List[str]:
    d = os.path.join(cache_dir, tag)
    if not os.path.isdir(d):
        return []
    pat = re.compile(rf"^{re.escape(tag)}_rank{rank}_step\d{{6}}\.pt$")
    files = [os.path.join(d, fn) for fn in os.listdir(d) if pat.match(fn)]
    return sorted(files)


def _cache_meta_path(cache_dir: str) -> str:
    return os.path.join(cache_dir, "feature_cache_meta.json")


def _fingerprint_file(path: str, head_bytes: int = 1024 * 1024) -> Dict[str, Any]:
    path = str(path or "")
    if not path:
        return {"path": "", "exists": False}
    ap = os.path.abspath(path)
    if not os.path.exists(ap):
        return {"path": ap.replace("\\", "/"), "exists": False}
    st = os.stat(ap)
    h = hashlib.sha1()
    try:
        with open(ap, "rb") as f:
            h.update(f.read(int(head_bytes)))
        sha1_head = h.hexdigest()
    except Exception:
        sha1_head = ""
    return {
        "path": ap.replace("\\", "/"),
        "exists": True,
        "size_bytes": int(st.st_size),
        "mtime": float(st.st_mtime),
        "sha1_head": sha1_head,
    }


def write_feature_cache_meta(
    cache_dir: str,
    tags: Sequence[str],
    args: argparse.Namespace,
    save_dtype: torch.dtype,
) -> None:
    if not is_main_process():
        return
    _safe_makedirs(cache_dir)
    meta = {
        "schema_version": 1,
        "created_at_unix": float(time.time()),
        "world_size": int(get_world_size()),
        "save_dtype": str(save_dtype).replace("torch.", ""),
        "tags": list(tags),
        "registry_json": os.path.abspath(str(args.registry_json)).replace("\\", "/") if str(args.registry_json).strip() else "",
        "data_root": os.path.abspath(str(args.data_root)).replace("\\", "/") if str(args.data_root).strip() else "",
        "pattern": str(args.pattern),
        "behavior_key_templates": str(args.behavior_key_templates),
        "behavior_lengths_key_templates": str(args.behavior_lengths_key_templates),
        "beh_channels": int(args.beh_channels),
        "backbone_ckpt_fp": _fingerprint_file(str(args.backbone_ckpt)),
    }
    tmp = _cache_meta_path(cache_dir) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    os.replace(tmp, _cache_meta_path(cache_dir))
    ddp_print(f"[FeatCache] wrote meta: {_cache_meta_path(cache_dir)}")


def validate_feature_cache_meta_or_raise(
    cache_dir: str,
    tags: Sequence[str],
    args: argparse.Namespace,
    save_dtype: torch.dtype,
    allow_mismatch: bool = False,
) -> None:
    meta_path = _cache_meta_path(cache_dir)
    problems: List[str] = []
    if not os.path.exists(meta_path):
        problems.append(f"missing cache meta: {meta_path}")
    else:
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as exc:
            meta = {}
            problems.append(f"could not read cache meta: {exc}")
        if meta:
            if int(meta.get("world_size", -1)) != int(get_world_size()):
                problems.append(f"world_size mismatch: cache={meta.get('world_size')} current={get_world_size()}")
            cur_dtype = str(save_dtype).replace("torch.", "")
            if str(meta.get("save_dtype", "")) != cur_dtype:
                problems.append(f"save_dtype mismatch: cache={meta.get('save_dtype')} current={cur_dtype}")
            if str(meta.get("behavior_key_templates", "")) != str(args.behavior_key_templates):
                problems.append("behavior_key_templates mismatch")
            if str(meta.get("behavior_lengths_key_templates", "")) != str(args.behavior_lengths_key_templates):
                problems.append("behavior_lengths_key_templates mismatch")
            if int(meta.get("beh_channels", -1)) != int(args.beh_channels):
                problems.append(f"beh_channels mismatch: cache={meta.get('beh_channels')} current={args.beh_channels}")
            cached_reg = str(meta.get("registry_json", ""))
            cur_reg = os.path.abspath(str(args.registry_json)).replace("\\", "/") if str(args.registry_json).strip() else ""
            if cached_reg != cur_reg:
                problems.append(f"registry_json mismatch: cache={cached_reg} current={cur_reg}")
            cur_ckpt_fp = _fingerprint_file(str(args.backbone_ckpt))
            cached_ckpt_fp = meta.get("backbone_ckpt_fp", {}) or {}
            for k in ("path", "size_bytes", "sha1_head"):
                if str(cached_ckpt_fp.get(k, "")) != str(cur_ckpt_fp.get(k, "")):
                    problems.append(f"backbone_ckpt fingerprint mismatch at {k}")
                    break
            cached_tags = set(meta.get("tags", []))
            missing_tags = [t for t in tags if t not in cached_tags]
            if missing_tags:
                problems.append(f"cache meta missing tags: {missing_tags}")
    for tag in tags:
        if not bool(cache_is_done(cache_dir, tag, get_rank())):
            # Empty eval splits are allowed by callers through allow_empty loaders, but
            # train tags should still have DONE files. This is only a warning in
            # allow_mismatch mode.
            problems.append(f"tag={tag} rank={get_rank()} missing DONE flag")
    if problems:
        msg = "\n".join(["[FeatCache] validation failed:"] + [f"  - {p}" for p in problems])
        if allow_mismatch:
            ddp_print(msg)
            ddp_print("[FeatCache] feature_cache_allow_mismatch=1; continuing anyway.")
        else:
            raise RuntimeError(msg + "\nSet --feature_cache_allow_mismatch 1 to proceed, or rebuild the cache.")
    else:
        ddp_print("[FeatCache] meta validation passed.")


@torch.no_grad()
def dump_feature_cache_from_loader(
    tag: str,
    backbone: PatchContinuousAxialAR,
    dl: Optional[DataLoader],
    cache_dir: str,
    device: str,
    amp_dtype: torch.dtype,
    save_dtype: torch.dtype,
    force: bool = False,
    max_batches: int = -1,
) -> None:
    if dl is None:
        return
    rank = get_rank()
    out_dir = os.path.join(cache_dir, tag)
    _safe_makedirs(out_dir)
    if force:
        for fp in list_cache_files(cache_dir, tag, rank):
            try:
                os.remove(fp)
            except Exception:
                pass
        try:
            os.remove(_done_flag(cache_dir, tag, rank))
        except Exception:
            pass
    if (not force) and cache_is_done(cache_dir, tag, rank) and list_cache_files(cache_dir, tag, rank):
        ddp_print(f"[FeatCache] {tag} rank{rank}: already done, skip")
        if ddp_is_initialized():
            dist.barrier()
        return
    ddp_print(f"[FeatCache] dumping {tag} rank{rank} -> {out_dir}")
    backbone.eval()
    use_amp = str(device).startswith("cuda") and amp_dtype in (torch.float16, torch.bfloat16)
    t0 = time.time()
    n_steps = 0
    for step, batch in enumerate(dl):
        if int(max_batches) > 0 and step >= int(max_batches):
            break
        xBNT = batch["xBNT"]
        lengths = batch["lengths"]
        session_idB = batch["session_idB"]
        neuron_offset = int(batch["neuron_offset"][0].item())
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            h, p_lengths, neuron_idsBN = backbone_encode_continuous_patches(
                backbone, xBNT, lengths, session_idB, neuron_offset, device
            )
        pack = {
            "hBNTD": h.to(dtype=save_dtype).cpu(),
            "lengths": lengths.to(torch.int32).cpu(),
            "p_lengths": p_lengths.to(torch.int32).cpu(),
            "neuron_idsBN": neuron_idsBN.to(torch.int32).cpu(),
            "session_idB": session_idB.to(torch.int32).cpu(),
            "neuron_offset": batch["neuron_offset"].to(torch.int32).cpu(),
            "trial_idxB": batch["trial_idxB"].to(torch.int32).cpu(),
            "behBCT": batch["behBCT"].to(dtype=save_dtype).cpu(),
            "beh_lengths": batch["beh_lengths"].to(torch.int32).cpu(),
        }
        fp = os.path.join(out_dir, f"{tag}_rank{rank}_step{step:06d}.pt")
        torch.save(pack, fp)
        n_steps += 1
    mark_cache_done(cache_dir, tag, rank)
    elapsed = ddp_max_float(time.time() - t0, device=device)
    ddp_print(f"[FeatCache] {tag} done, steps={n_steps}, time={elapsed/60.0:.2f} min")
    if ddp_is_initialized():
        dist.barrier()


class FeatureBatchFileDataset(Dataset):
    def __init__(self, files: Sequence[str]):
        self.files = list(files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        return torch.load(self.files[int(idx)], map_location="cpu")


class EpochFileBatchSampler(Sampler[List[int]]):
    def __init__(self, dataset_len: int, shuffle: bool = True, seed: int = 0):
        self.dataset_len = int(dataset_len)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        idxs = list(range(self.dataset_len))
        if self.shuffle and len(idxs) > 1:
            rng = random.Random(self.seed + self.epoch * 10007)
            rng.shuffle(idxs)
        for idx in idxs:
            yield [idx]

    def __len__(self) -> int:
        return self.dataset_len


def make_feature_cache_loader(cache_dir: str, tag: str, shuffle: bool, seed: int, num_workers: int, allow_empty: bool = False) -> DataLoader:
    rank = get_rank()
    files = list_cache_files(cache_dir, tag, rank)
    if len(files) == 0 and not allow_empty:
        raise FileNotFoundError(f"No cache files for tag={tag} rank={rank} in {cache_dir}")
    if len(files) == 0:
        ddp_print(f"[FeatCache][WARN] empty cache loader tag={tag} rank={rank}")
    ds = FeatureBatchFileDataset(files)
    sampler = EpochFileBatchSampler(len(ds), shuffle=shuffle, seed=seed)
    kwargs = dict(batch_sampler=sampler, num_workers=int(num_workers), pin_memory=True, collate_fn=lambda xs: xs[0])
    if int(num_workers) > 0:
        kwargs.update(dict(persistent_workers=True, prefetch_factor=2))
    return DataLoader(ds, **kwargs)

__all__ = [name for name in globals() if not name.startswith('__')]
