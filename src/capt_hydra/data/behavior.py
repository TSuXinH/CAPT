# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.decoding.utils import *

# ============================================================
# Multi-session continuous + behavior data loading
# ============================================================

def find_first_existing_key(data: np.lib.npyio.NpzFile, templates: Sequence[str], split: str) -> Optional[str]:
    for tpl in templates:
        key = str(tpl).format(split=split)
        if key in data:
            return key
    return None


def normalize_behavior_trial(arr: np.ndarray, beh_channels: Optional[int]) -> np.ndarray:
    y = np.asarray(arr, dtype=np.float32)
    if y.ndim != 2:
        raise ValueError(f"Behavior trial must be 2D [C,T] or [T,C], got {y.shape}")
    if beh_channels is None:
        return y if y.shape[0] <= y.shape[1] else y.T
    c = int(beh_channels)
    if y.shape[0] == c:
        return y
    if y.shape[1] == c:
        return y.T
    raise ValueError(f"Behavior shape {y.shape} incompatible with beh_channels={c}")


def _read_split_arrays(
    npz_path: str,
    split: str,
    behavior_key_templates: Sequence[str],
    behavior_lengths_key_templates: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    x_key = f"{split}_padded_X"
    len_key = f"{split}_lengths"
    id_key = f"{split}_trial_ids"
    with np.load(npz_path, allow_pickle=True) as z:
        if x_key not in z or len_key not in z:
            raise KeyError(f"{npz_path} missing '{x_key}' or '{len_key}'")
        y_key = find_first_existing_key(z, behavior_key_templates, split)
        if y_key is None:
            raise KeyError(f"{npz_path}: cannot find behavior key for split={split}; tried {list(behavior_key_templates)}")
        y_len_key = find_first_existing_key(z, behavior_lengths_key_templates, split)
        xs = np.asarray(z[x_key], dtype=np.float32)
        x_lengths = np.asarray(z[len_key]).astype(np.int64)
        ys = np.asarray(z[y_key], dtype=np.float32)
        y_lengths = np.asarray(z[y_len_key]).astype(np.int64) if y_len_key is not None else None
        trial_ids = np.asarray(z[id_key]) if id_key in z else None
    return xs, x_lengths, ys, y_lengths, trial_ids


def load_continuous_behavior_npz_for_splits(
    npz_path: str,
    splits: Sequence[str],
    patch_len: int,
    behavior_key_templates: Sequence[str],
    behavior_lengths_key_templates: Sequence[str],
    beh_channels: int,
    min_used_len: int,
) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for split in splits:
        try:
            xs, x_lengths, ys, y_lengths, trial_ids = _read_split_arrays(
                npz_path, split, behavior_key_templates, behavior_lengths_key_templates
            )
        except KeyError:
            out[split] = []
            continue
        if xs.ndim != 3:
            raise ValueError(f"{npz_path}:{split}_padded_X must be [B,N,T], got {xs.shape}")
        if ys.ndim != 3:
            raise ValueError(f"{npz_path}:{split} behavior must be [B,C,T] or [B,T,C], got {ys.shape}")
        if xs.shape[0] != len(x_lengths) or ys.shape[0] != xs.shape[0]:
            raise ValueError(f"{npz_path}:{split} inconsistent B: xs={xs.shape}, ys={ys.shape}, lengths={x_lengths.shape}")
        if y_lengths is not None and len(y_lengths) != xs.shape[0]:
            raise ValueError(f"{npz_path}:{split} behavior length mismatch")

        required_len = max(int(min_used_len), int(patch_len))
        items: List[Dict[str, Any]] = []
        dropped = 0
        for i in range(xs.shape[0]):
            x_i = np.asarray(xs[i], dtype=np.float32)
            y_i = normalize_behavior_trial(ys[i], beh_channels=beh_channels)
            x_len = int(x_lengths[i])
            y_len = int(y_lengths[i]) if y_lengths is not None else int(y_i.shape[1])
            used_len = min(x_len, y_len, int(x_i.shape[1]), int(y_i.shape[1]))
            used_len = (used_len // int(patch_len)) * int(patch_len)
            if used_len < required_len:
                dropped += 1
                continue
            items.append({
                "x": x_i[:, :used_len].astype(np.float32, copy=False),
                "y": y_i[:, :used_len].astype(np.float32, copy=False),
                "length": int(used_len),
                "trial_idx": int(i),
                "trial_id": "" if trial_ids is None else str(trial_ids[i]),
            })
        if items:
            n0 = int(items[0]["x"].shape[0])
            c0 = int(items[0]["y"].shape[0])
            for j, item in enumerate(items):
                if int(item["x"].shape[0]) != n0:
                    raise ValueError(f"{npz_path}:{split} inconsistent N at trial {j}")
                if int(item["y"].shape[0]) != c0:
                    raise ValueError(f"{npz_path}:{split} inconsistent C at trial {j}")
            ddp_print(
                f"[Load][{os.path.basename(npz_path)}][{split}] kept={len(items)} dropped={dropped} "
                f"N={n0} C={c0} T=[{min(x['length'] for x in items)},{max(x['length'] for x in items)}]"
            )
        out[split] = items
    return out


def load_registry_paths(registry_json: str) -> List[str]:
    with open(registry_json, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        if isinstance(obj.get("paths", None), list):
            return [str(p) for p in obj["paths"]]
        if isinstance(obj.get("npz_list", None), list):
            return [str(p) for p in obj["npz_list"]]
    raise ValueError(f"Unrecognized registry format in {registry_json}; expected dict with 'paths' or 'npz_list'.")


def discover_npz_paths(data_root: str, pattern: str, registry_json: Optional[str], exclude_filename_contains: Sequence[str]) -> List[str]:
    if registry_json and str(registry_json).strip():
        paths = load_registry_paths(registry_json)
        if not paths:
            raise FileNotFoundError(f"Registry is empty: {registry_json}")
        return paths
    paths = sorted(glob.glob(os.path.join(str(data_root), "**", str(pattern)), recursive=True))
    out = []
    for p in paths:
        base = os.path.basename(p)
        if any(tok and tok in base for tok in exclude_filename_contains):
            continue
        out.append(p)
    if not out:
        raise FileNotFoundError(f"No npz found under {data_root} pattern={pattern}")
    return out


def build_sessions_and_cache(
    data_root: str,
    pattern: str,
    registry_json: Optional[str],
    splits: Sequence[str],
    patch_len: int,
    behavior_key_templates: Sequence[str],
    behavior_lengths_key_templates: Sequence[str],
    beh_channels: int,
    min_used_len: int,
) -> Tuple[List[dict], Dict[str, Any], Dict[str, Dict[str, List[Dict[str, Any]]]]]:
    paths = discover_npz_paths(
        data_root=data_root,
        pattern=pattern,
        registry_json=registry_json,
        exclude_filename_contains=("meta",),
    )
    sessions: List[dict] = []
    cache: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    neuron_offset = 0
    for sid, p in enumerate(paths):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing npz path: {p}")
        sp_data = load_continuous_behavior_npz_for_splits(
            p,
            splits=splits,
            patch_len=patch_len,
            behavior_key_templates=behavior_key_templates,
            behavior_lengths_key_templates=behavior_lengths_key_templates,
            beh_channels=beh_channels,
            min_used_len=min_used_len,
        )
        cache[p] = sp_data
        n_neurons = None
        for sp in splits:
            if sp_data.get(sp):
                n_neurons = int(sp_data[sp][0]["x"].shape[0])
                break
        if n_neurons is None:
            raise ValueError(f"No usable trials in any split for {p}")
        sessions.append({
            "path": p,
            "session_id": int(sid),
            "neuron_offset": int(neuron_offset),
            "n_neurons": int(n_neurons),
            "n_train": int(len(sp_data.get("train", []))),
            "n_val": int(len(sp_data.get("val", []))),
            "n_test": int(len(sp_data.get("test", []))),
        })
        neuron_offset += int(n_neurons)
    meta = {
        "n_sessions": int(len(sessions)),
        "n_neurons_total": int(neuron_offset),
        "sessions": sessions,
        "paths": paths,
    }
    return sessions, meta, cache


def filter_sessions_by_root(sessions: List[dict], root: Optional[str]) -> List[int]:
    if root is None or str(root).strip() == "":
        return list(range(len(sessions)))
    sids = []
    for s in sessions:
        if is_under_root(s["path"], root):
            sids.append(int(s["session_id"]))
    return sids


class MultiSessionContinuousBehaviorDataset(Dataset):
    def __init__(self, sessions: List[dict], cache: Dict[str, Dict[str, List[Dict[str, Any]]]], split: str,
                 selected_session_ids: Optional[Sequence[int]] = None):
        assert split in ("train", "val", "test")
        self.sessions = sessions
        self.cache = cache
        self.split = split
        selected = None if selected_session_ids is None else set(int(x) for x in selected_session_ids)
        self.refs: List[dict] = []
        for s in sessions:
            sid = int(s["session_id"])
            if selected is not None and sid not in selected:
                continue
            n_trials = int(s.get(f"n_{split}", 0))
            for ti in range(n_trials):
                self.refs.append({
                    "path": s["path"],
                    "session_id": sid,
                    "neuron_offset": int(s["neuron_offset"]),
                    "n_neurons": int(s["n_neurons"]),
                    "trial_idx": int(ti),
                })

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.refs[int(idx)]
        item = self.cache[r["path"]][self.split][r["trial_idx"]]
        return {
            "xNT": torch.from_numpy(np.asarray(item["x"], dtype=np.float32)),
            "behCT": torch.from_numpy(np.asarray(item["y"], dtype=np.float32)),
            "length": int(item["length"]),
            "session_id": int(r["session_id"]),
            "neuron_offset": int(r["neuron_offset"]),
            "trial_idx": int(item.get("trial_idx", r["trial_idx"])),
            "trial_id": str(item.get("trial_id", "")),
        }


class SessionBatchSampler(Sampler[List[int]]):
    def __init__(self, dataset: MultiSessionContinuousBehaviorDataset, batch_size: int,
                 shuffle: bool = True, seed: int = 0, drop_last: bool = False):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.sid2idx: Dict[int, List[int]] = {}
        for i, r in enumerate(dataset.refs):
            sid = int(r["session_id"])
            self.sid2idx.setdefault(sid, []).append(i)
        self.session_ids = sorted(self.sid2idx.keys())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 10007)
        sids = self.session_ids[:]
        if self.shuffle:
            rng.shuffle(sids)
        for sid in sids:
            idxs = self.sid2idx[sid][:]
            if self.shuffle:
                rng.shuffle(idxs)
            for i in range(0, len(idxs), self.batch_size):
                batch = idxs[i:i + self.batch_size]
                if not batch:
                    continue
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                yield batch

    def __len__(self) -> int:
        total = 0
        for sid in self.session_ids:
            n = len(self.sid2idx[sid])
            total += n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size
        return total


class DDPSessionBatchSampler(SessionBatchSampler):
    def __init__(self, dataset: MultiSessionContinuousBehaviorDataset, batch_size: int,
                 shuffle: bool = True, seed: int = 0, drop_last: bool = False,
                 num_replicas: Optional[int] = None, rank: Optional[int] = None,
                 pad_to_world_size: bool = True):
        super().__init__(dataset, batch_size, shuffle, seed, drop_last)
        self.num_replicas = int(num_replicas) if num_replicas is not None else get_world_size()
        self.rank = int(rank) if rank is not None else get_rank()
        self.pad_to_world_size = bool(pad_to_world_size)

    def _all_batches(self) -> List[List[int]]:
        rng = random.Random(self.seed + self.epoch * 10007)
        sids = self.session_ids[:]
        if self.shuffle:
            rng.shuffle(sids)
        batches: List[List[int]] = []
        for sid in sids:
            idxs = self.sid2idx[sid][:]
            if self.shuffle:
                rng.shuffle(idxs)
            for i in range(0, len(idxs), self.batch_size):
                b = idxs[i:i + self.batch_size]
                if not b:
                    continue
                if self.drop_last and len(b) < self.batch_size:
                    continue
                batches.append(b)
        if self.pad_to_world_size and self.num_replicas > 1 and len(batches) > 0:
            rem = len(batches) % self.num_replicas
            if rem != 0:
                batches.extend(batches[: self.num_replicas - rem])
        return batches

    def __iter__(self):
        batches = self._all_batches()
        if self.num_replicas <= 1:
            yield from batches
        else:
            for b in batches[self.rank::self.num_replicas]:
                yield b

    def __len__(self) -> int:
        batches = self._all_batches()
        if self.num_replicas <= 1:
            return len(batches)
        return (len(batches) - self.rank + self.num_replicas - 1) // self.num_replicas


def collate_padT_continuous_behavior(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not batch:
        raise ValueError("empty batch")
    sid0 = int(batch[0]["session_id"])
    n0 = int(batch[0]["xNT"].shape[0])
    c0 = int(batch[0]["behCT"].shape[0])
    for b in batch:
        if int(b["session_id"]) != sid0:
            raise ValueError("Batch must contain one session only")
        if int(b["xNT"].shape[0]) != n0:
            raise ValueError("Batch N mismatch")
        if int(b["behCT"].shape[0]) != c0:
            raise ValueError("Batch C mismatch")
    lengths = torch.tensor([int(b["length"]) for b in batch], dtype=torch.long)
    tmax = int(lengths.max().item())
    xBNT = torch.zeros((len(batch), n0, tmax), dtype=torch.float32)
    behBCT = torch.zeros((len(batch), c0, tmax), dtype=torch.float32)
    session_idB = torch.tensor([sid0] * len(batch), dtype=torch.long)
    neuron_offset = int(batch[0]["neuron_offset"])
    trial_idxB = torch.tensor([int(b["trial_idx"]) for b in batch], dtype=torch.long)
    trial_idB = [str(b.get("trial_id", "")) for b in batch]
    for i, b in enumerate(batch):
        L = int(b["length"])
        xBNT[i, :, :L] = b["xNT"][:, :L]
        behBCT[i, :, :L] = b["behCT"][:, :L]
    return {
        "xBNT": xBNT,
        "lengths": lengths,
        "behBCT": behBCT,
        "beh_lengths": lengths.clone(),
        "session_idB": session_idB,
        "neuron_offset": torch.tensor([neuron_offset] * len(batch), dtype=torch.long),
        "trial_idxB": trial_idxB,
        "trial_idB": trial_idB,
    }


def make_loader(
    sessions: List[dict],
    cache: Dict[str, Any],
    split: str,
    selected_sids: Sequence[int],
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    ddp: bool,
    rank: int,
    world_size: int,
    pad_to_world_size: bool = True,
) -> DataLoader:
    ds = MultiSessionContinuousBehaviorDataset(sessions, cache, split, selected_session_ids=selected_sids)
    if len(ds) == 0:
        ddp_print(f"[WARN] Empty dataset for split={split}, selected_sids={len(selected_sids)}")
    if ddp and int(world_size) > 1:
        sampler = DDPSessionBatchSampler(ds, batch_size=batch_size, shuffle=shuffle, seed=seed,
                                         num_replicas=world_size, rank=rank, pad_to_world_size=pad_to_world_size)
    else:
        sampler = SessionBatchSampler(ds, batch_size=batch_size, shuffle=shuffle, seed=seed)
    kwargs = dict(
        batch_sampler=sampler,
        num_workers=int(num_workers),
        pin_memory=True,
        collate_fn=collate_padT_continuous_behavior,
    )
    if int(num_workers) > 0:
        kwargs.update(dict(persistent_workers=True, prefetch_factor=2))
    return DataLoader(ds, **kwargs)


__all__ = [name for name in globals() if not name.startswith('__')]
