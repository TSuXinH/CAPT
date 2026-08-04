# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.forecasting.utils import *

# =========================
# Multi-session continuous builder
# =========================

def load_continuous_npz_for_splits(
    npz_path: str,
    splits: Sequence[str] = ("train", "val", "test"),
    min_T: int = 2,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with np.load(npz_path, allow_pickle=True) as z:
        for split in splits:
            x_key = f"{split}_padded_X"
            len_key = f"{split}_lengths"
            id_key = f"{split}_trial_ids"
            if x_key not in z or len_key not in z:
                continue
            xs = np.asarray(z[x_key], dtype=np.float32)
            lengths = np.asarray(z[len_key]).astype(np.int64)
            trial_ids = np.asarray(z[id_key]) if id_key in z else None
            if xs.ndim != 3:
                raise ValueError(f"{npz_path}:{x_key} must be [B,N,Tpad], got {xs.shape}")
            if xs.shape[0] != len(lengths):
                raise ValueError(f"{npz_path}:{x_key} mismatch xs.shape[0]={xs.shape[0]} len(lengths)={len(lengths)}")
            trials: List[np.ndarray] = []
            kept_ids: List[Any] = []
            n_neurons = None
            for i in range(xs.shape[0]):
                Li = int(lengths[i])
                if Li < int(min_T):
                    continue
                arr = xs[i, :, :Li].astype(np.float32, copy=False)
                if arr.ndim != 2:
                    raise ValueError(f"{npz_path}:{x_key}[{i}] must be [N,T], got {arr.shape}")
                if n_neurons is None:
                    n_neurons = int(arr.shape[0])
                elif int(arr.shape[0]) != int(n_neurons):
                    raise ValueError(f"{npz_path}:{split} inconsistent N: expected {n_neurons}, got {arr.shape[0]}")
                trials.append(arr)
                if trial_ids is not None:
                    kept_ids.append(trial_ids[i])
            out[split] = {
                "trials": trials,
                "trial_ids": None if trial_ids is None else np.asarray(kept_ids),
                "n_neurons": int(n_neurons) if n_neurons is not None else 0,
            }
    return out


class MultiSessionContinuousDataset(Dataset):
    def __init__(
        self,
        sessions: List[dict],
        split: str,
        preload: bool = False,
        cache: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    ):
        assert split in ("train", "val", "test")
        self.sessions = sessions
        self.split = split
        self.preload = preload
        self._shared_cache = cache
        self._local_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.refs: List[Dict[str, Any]] = []
        for s in sessions:
            n_trials = int(s.get(f"n_{split}", 0))
            split_lengths = s.get(f"{split}_lengths", None)
            for ti in range(n_trials):
                ref = dict(
                    path=s["path"],
                    session_id=int(s["session_id"]),
                    neuron_offset=int(s["neuron_offset"]),
                    trial_idx=int(ti),
                )
                if split_lengths is not None and ti < len(split_lengths):
                    ref["length"] = int(split_lengths[ti])
                self.refs.append(ref)

    def __len__(self) -> int:
        return len(self.refs)

    def _get_split_data(self, path: str) -> Dict[str, Dict[str, Any]]:
        if self._shared_cache is not None and path in self._shared_cache:
            return self._shared_cache[path]
        if path not in self._local_cache:
            self._local_cache[path] = load_continuous_npz_for_splits(path)
        return self._local_cache[path]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.refs[idx]
        split_data = self._get_split_data(r["path"])[self.split]
        xNT = np.asarray(split_data["trials"][r["trial_idx"]], dtype=np.float32)
        trial_ids = split_data.get("trial_ids", None)
        trial_id = None if trial_ids is None else trial_ids[r["trial_idx"]]
        return {
            "xNT": torch.from_numpy(xNT),
            "length": int(xNT.shape[1]),
            "N": int(xNT.shape[0]),
            "session_id": int(r["session_id"]),
            "neuron_offset": int(r["neuron_offset"]),
            "trial_idx": int(r["trial_idx"]),
            "trial_id": "" if trial_id is None else str(trial_id),
        }


def collate_fixedN_padT_continuous(
    batch: List[dict],
    n_sub: int,
    deterministic: bool = False,
    base_seed: int = 0,
):
    B = len(batch)
    lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)
    Tmax = int(lengths.max().item())
    if int(n_sub) <= 0:
        if B != 1:
            raise ValueError("n_sub<=0 (all neurons) requires batch_size=1")
        n_sub_eff = int(batch[0]["N"])
    else:
        n_sub_eff = int(n_sub)
    xBNT = torch.zeros((B, n_sub_eff, Tmax), dtype=torch.float32)
    session_idB = torch.tensor([b["session_id"] for b in batch], dtype=torch.long)
    neuron_idsBN = torch.empty((B, n_sub_eff), dtype=torch.long)
    trial_idxB = torch.tensor([b["trial_idx"] for b in batch], dtype=torch.long)
    trial_idB = [b.get("trial_id", "") for b in batch]
    for i, b in enumerate(batch):
        xNT = b["xNT"]
        N, T = xNT.shape
        if int(n_sub) <= 0:
            xBNT[i, :, :T] = xNT
            neuron_idsBN[i] = int(b["neuron_offset"]) + torch.arange(N, dtype=torch.long)
        else:
            if deterministic:
                seed_i = int(base_seed) ^ _stable_int_hash(f"{int(b['session_id'])}_{int(b['trial_idx'])}")
                g = torch.Generator()
                g.manual_seed(seed_i)
                if N >= n_sub_eff:
                    idx = torch.randperm(N, generator=g)[:n_sub_eff]
                else:
                    idx = torch.randint(0, N, (n_sub_eff,), generator=g)
            else:
                if N >= n_sub_eff:
                    idx = torch.randperm(N)[:n_sub_eff]
                else:
                    idx = torch.randint(0, N, (n_sub_eff,))
            sub = xNT.index_select(0, idx)
            xBNT[i, :, :T] = sub
            neuron_idsBN[i] = int(b["neuron_offset"]) + idx
    return {
        "xBNT": xBNT,
        "lengths": lengths,
        "session_idB": session_idB,
        "neuron_idsBN": neuron_idsBN,
        "trial_idxB": trial_idxB,
        "trial_idB": trial_idB,
    }



def _discover_npz_paths(
    data_root: str,
    pattern: str = "*.npz",
    exclude_dir_prefix=("prev_",),
    exclude_filename_contains=("meta",),
    registry_json: Optional[str] = None,
) -> List[str]:
    paths = sorted(glob.glob(os.path.join(data_root, "**", pattern), recursive=True))
    npz_list: List[str] = []
    for p in paths:
        parent = os.path.basename(os.path.dirname(p))
        base = os.path.basename(p)
        if any(parent.startswith(pref) for pref in exclude_dir_prefix):
            continue
        if exclude_filename_contains and any(str(tok) in base for tok in exclude_filename_contains):
            continue
        npz_list.append(p)
    if len(npz_list) == 0:
        raise FileNotFoundError(f"No npz found under {data_root} pattern={pattern}")
    if registry_json:
        if os.path.exists(registry_json):
            with open(registry_json, "r", encoding="utf-8") as f:
                registry = json.load(f)
        else:
            registry = {"paths": []}
        known = set(registry.get("paths", []))
        for p in npz_list:
            if p not in known:
                registry.setdefault("paths", []).append(p)
        os.makedirs(os.path.dirname(registry_json) or ".", exist_ok=True)
        with open(registry_json, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2)
        npz_set = set(npz_list)
        npz_list = [p for p in registry.get("paths", []) if p in npz_set]
    return npz_list


def _npz_npy_shape(npz_path: str, array_key: str) -> Optional[Tuple[int, ...]]:
    """Read only the .npy header stored inside an npz file.

    np.load(npz_path)[array_key].shape can materialize the full array for
    compressed npz files. This helper reads only the small header, which keeps
    DDP startup fast and avoids every rank loading all traces just to build the
    session index.
    """
    member = array_key if array_key.endswith(".npy") else f"{array_key}.npy"
    try:
        with zipfile.ZipFile(npz_path, "r") as zf:
            if member not in zf.namelist():
                return None
            with zf.open(member, "r") as f:
                version = np.lib.format.read_magic(f)
                # NumPy no longer exposes the private _read_array_header in some
                # versions. Use the public version-specific readers instead so
                # metadata-only indexing works across NumPy releases.
                if version == (1, 0):
                    shape, _fortran, _dtype = np.lib.format.read_array_header_1_0(f)
                elif version == (2, 0):
                    shape, _fortran, _dtype = np.lib.format.read_array_header_2_0(f)
                else:
                    # npz generated by newer NumPy may still be readable by np.load;
                    # fall back to that path rather than silently dropping the session.
                    with np.load(npz_path, allow_pickle=True) as z:
                        if array_key not in z:
                            return None
                        shape = z[array_key].shape
                return tuple(int(x) for x in shape)
    except Exception:
        return None


def _load_lengths_array(npz_path: str, split: str) -> Optional[np.ndarray]:
    len_key = f"{split}_lengths"
    try:
        with np.load(npz_path, allow_pickle=True) as z:
            if len_key not in z:
                return None
            return np.asarray(z[len_key]).astype(np.int64)
    except Exception:
        return None


def build_session_index_metadata(
    data_root: str,
    pattern: str = "*.npz",
    exclude_dir_prefix=("prev_",),
    registry_json: Optional[str] = None,
    min_T: int = 2,
    verbose: bool = True,
) -> Tuple[List[dict], Dict[str, Any]]:
    """Build global session/neuron metadata without loading full trace arrays."""
    npz_list = _discover_npz_paths(
        data_root=data_root,
        pattern=pattern,
        exclude_dir_prefix=exclude_dir_prefix,
        registry_json=registry_json,
    )
    if verbose and is_main_process():
        print(f"[Data] discovered {len(npz_list)} session npz files under {data_root} (metadata-only index)")
    sessions: List[dict] = []
    neuron_offset = 0
    for sid, p in enumerate(npz_list):
        n_neurons = 0
        session_info: Dict[str, Any] = dict(path=p, session_id=int(sid), neuron_offset=int(neuron_offset))
        for split in ("train", "val", "test"):
            shape = _npz_npy_shape(p, f"{split}_padded_X")
            lengths = _load_lengths_array(p, split)
            if shape is None or lengths is None:
                session_info[f"n_{split}"] = 0
                session_info[f"{split}_lengths"] = []
                session_info[f"{split}_timepoints"] = 0
                session_info[f"{split}_max_len"] = 0
                continue
            if len(shape) != 3:
                raise ValueError(f"{p}:{split}_padded_X must be [B,N,Tpad], got {shape}")
            if int(shape[0]) != int(len(lengths)):
                raise ValueError(f"{p}:{split}_padded_X shape[0]={shape[0]} but len({split}_lengths)={len(lengths)}")
            if n_neurons == 0:
                n_neurons = int(shape[1])
            elif int(shape[1]) != int(n_neurons):
                raise ValueError(f"{p}:{split} inconsistent N: expected {n_neurons}, got {shape[1]}")
            kept = [int(x) for x in lengths.tolist() if int(x) >= int(min_T)]
            session_info[f"n_{split}"] = int(len(kept))
            session_info[f"{split}_lengths"] = kept
            session_info[f"{split}_timepoints"] = int(sum(kept))
            session_info[f"{split}_max_len"] = int(max(kept)) if kept else 0
        session_info["n_neurons"] = int(n_neurons)
        sessions.append(session_info)
        neuron_offset += int(n_neurons)
    meta = dict(
        n_sessions=len(sessions),
        n_neurons_total=int(neuron_offset),
        sessions=sessions,
        npz_list=npz_list,
    )
    return sessions, meta


def build_session_index_continuous(
    data_root: str,
    pattern: str = "*.npz",
    exclude_dir_prefix=("prev_",),
    registry_json: Optional[str] = None,
    preload: bool = False,
    min_T: int = 2,
):
    """Backward-compatible builder.

    When preload=False this now uses a metadata-only index instead of loading
    every trace. When preload=True it keeps the original behavior and returns a
    shared_cache for all sessions; this path is mainly for single-process use.
    DDP uses the local-preload session sharded builder below.
    """
    if not preload:
        return build_session_index_metadata(
            data_root=data_root,
            pattern=pattern,
            exclude_dir_prefix=exclude_dir_prefix,
            registry_json=registry_json,
            min_T=min_T,
        )
    sessions_meta, meta = build_session_index_metadata(
        data_root=data_root,
        pattern=pattern,
        exclude_dir_prefix=exclude_dir_prefix,
        registry_json=registry_json,
        min_T=min_T,
    )
    if is_main_process():
        print(f"[Data] discovered {len(sessions_meta)} session npz files under {data_root} (excluding filenames containing 'meta')")
    shared_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
    sessions: List[dict] = []
    for i, s in enumerate(sessions_meta):
        p = s["path"]
        if is_main_process():
            print(f"[Data][session {i + 1}/{len(sessions_meta)}] {p}")
        split_data = load_continuous_npz_for_splits(p, min_T=min_T)
        shared_cache[p] = split_data
        ss = dict(s)
        for split in ("train", "val", "test"):
            ss[f"n_{split}"] = int(len(split_data.get(split, {}).get("trials", [])))
        sessions.append(ss)
    meta["sessions"] = sessions
    if preload:
        return sessions, meta, shared_cache
    return sessions, meta


def _session_load_value(s: dict, split: str, balance_by: str = "timepoints") -> int:
    if str(balance_by).lower() in ("trial", "trials", "count", "n"):
        return int(s.get(f"n_{split}", 0))
    return int(s.get(f"{split}_timepoints", 0))


def split_sessions_balanced(
    sessions: List[dict],
    world_size: int,
    split: str = "train",
    balance_by: str = "timepoints",
    include_zero: bool = False,
) -> List[List[dict]]:
    """Greedy bin-packing by trial count or total timepoints.

    include_zero=True is useful for session-level DDP sharding because we want
    each session to belong to exactly one rank across train/val/test, even if a
    session has no training trials after filtering.
    """
    world_size = max(1, int(world_size))
    shards: List[List[dict]] = [[] for _ in range(world_size)]
    loads = [0 for _ in range(world_size)]
    candidates = [
        s for s in sessions
        if include_zero or int(s.get(f"n_{split}", 0)) > 0
    ]
    ordered = sorted(
        candidates,
        key=lambda ss: _session_load_value(ss, split, balance_by),
        reverse=True,
    )
    for s in ordered:
        r = int(np.argmin(loads))
        shards[r].append(s)
        loads[r] += _session_load_value(s, split, balance_by)
    return shards


def preload_sessions_cache(
    sessions: List[dict],
    min_T: int,
    label: str = "local",
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
    unique: List[dict] = []
    seen = set()
    for s in sessions:
        p = s["path"]
        if p not in seen:
            unique.append(s)
            seen.add(p)
    for i, s in enumerate(unique):
        p = s["path"]
        print(f"[Preload][rank{get_rank()}][{label}][{i + 1}/{len(unique)}] {p}", force=True)
        cache[p] = load_continuous_npz_for_splits(p, min_T=min_T)
    return cache


class LocalPadLengthBucketSampler(Sampler[int]):
    """Sampler for already-sharded local datasets.

    It pads/repeats local indices so every rank has the same number of samples,
    and it orders samples into length-homogeneous mini-batches to reduce padding
    without changing the training objective.
    """

    def __init__(
        self,
        dataset,
        target_num_samples: int,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        bucket_width: int = 32,
    ):
        self.dataset = dataset
        self.target_num_samples = int(target_num_samples)
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.bucket_width = max(1, int(bucket_width))
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return self.target_num_samples

    def _length_of(self, idx: int) -> int:
        try:
            return int(self.dataset.refs[int(idx)].get("length", 1))
        except Exception:
            return 1

    def __iter__(self):
        n = len(self.dataset)
        if n <= 0:
            raise RuntimeError("LocalPadLengthBucketSampler got an empty local dataset.")
        g = np.random.RandomState(self.seed + self.epoch)
        base = np.arange(n)
        if self.shuffle:
            g.shuffle(base)
        if n >= self.target_num_samples:
            idx = base[:self.target_num_samples]
        else:
            extra = g.choice(base, size=self.target_num_samples - n, replace=True)
            idx = np.concatenate([base, extra], axis=0)
            if self.shuffle:
                g.shuffle(idx)
        buckets: Dict[int, List[int]] = {}
        for x in idx.tolist():
            b = self._length_of(int(x)) // self.bucket_width
            buckets.setdefault(int(b), []).append(int(x))
        batches: List[List[int]] = []
        for _b, vals in buckets.items():
            vals = list(vals)
            if self.shuffle:
                g.shuffle(vals)
            for st in range(0, len(vals), self.batch_size):
                batches.append(vals[st:st + self.batch_size])
        if self.shuffle:
            g.shuffle(batches)
        out: List[int] = []
        for batch in batches:
            out.extend(batch)
        return iter(out[:self.target_num_samples])


def build_multisession_continuous_loaders_fixedN(
    data_root: str,
    n_sub: int,
    pattern: str = "*.npz",
    batch_size: int = 8,
    eval_batch_size: int = 1,
    num_workers: int = 4,
    pin_memory: bool = True,
    preload: bool = False,
    exclude_dir_prefix=("prev_",),
    registry_json: Optional[str] = None,
    base_seed: int = 0,
    eval_all_neurons: bool = True,
    min_T: int = 2,
    ddp_session_shard: bool = False,
    session_balance_by: str = "timepoints",
    length_bucket_width: int = 32,
):
    sessions, meta = build_session_index_metadata(
        data_root=data_root,
        pattern=pattern,
        exclude_dir_prefix=exclude_dir_prefix,
        registry_json=registry_json,
        min_T=min_T,
    )
    already_ddp_sharded = bool(ddp_session_shard and _dist_avail_and_initialized())
    shared_cache = None
    train_sessions = sessions
    val_sessions = sessions
    test_sessions = sessions
    train_sampler = None
    if already_ddp_sharded:
        world = get_world_size()
        rank = get_rank()
        # Assign each session to exactly one rank, using train load as the
        # balancing criterion. Reusing the same session shard for val/test avoids
        # preloading the same session on different ranks just because split-wise
        # greedy assignment chose different owners.
        session_shards = split_sessions_balanced(
            sessions,
            world,
            split="train",
            balance_by=session_balance_by,
            include_zero=True,
        )
        train_sessions = session_shards[rank]
        val_sessions = session_shards[rank]
        test_sessions = session_shards[rank]
        local_train_n = sum(int(s.get("n_train", 0)) for s in train_sessions)
        local_train_tp = sum(int(s.get("train_timepoints", 0)) for s in train_sessions)
        dev = f"cuda:{get_local_rank()}" if torch.cuda.is_available() else "cpu"
        vec = torch.tensor([local_train_n, local_train_tp], device=dev, dtype=torch.long)
        dist.all_reduce(vec, op=dist.ReduceOp.MAX)
        target_train_n = _ceil_to_multiple(max(1, int(vec[0].item())), int(batch_size))
        if is_main_process():
            print(f"[Shard] DDP session-level sharding enabled, balance_by={session_balance_by}, target_train_samples_per_rank={target_train_n}")
        if preload:
            union: List[dict] = []
            seen = set()
            for part in (train_sessions, val_sessions, test_sessions):
                for ss in part:
                    if ss["path"] not in seen:
                        union.append(ss)
                        seen.add(ss["path"])
            shared_cache = preload_sessions_cache(union, min_T=min_T, label="session_shard")
            num_workers = 0
    else:
        if preload:
            shared_cache = preload_sessions_cache(sessions, min_T=min_T, label="all")
            num_workers = 0

    def _mk(split: str, sessions_used: List[dict], shuffle: bool, bs: int, det: bool, sampler=None):
        ds = MultiSessionContinuousDataset(
            sessions=sessions_used,
            split=split,
            preload=preload,
            cache=shared_cache,
        )
        n_sub_used = (-1 if (eval_all_neurons and split in ("val", "test")) else int(n_sub))
        if n_sub_used <= 0 and int(bs) != 1:
            raise ValueError("eval_all_neurons=True requires eval_batch_size=1")
        kwargs = dict(
            dataset=ds,
            batch_size=bs,
            sampler=sampler,
            shuffle=(shuffle and sampler is None),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            collate_fn=lambda b: collate_fixedN_padT_continuous(
                b,
                n_sub=n_sub_used,
                deterministic=det,
                base_seed=base_seed,
            ),
        )
        if num_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = 2
        return DataLoader(**kwargs)

    train_ds = MultiSessionContinuousDataset(train_sessions, split="train", preload=preload, cache=shared_cache)
    if already_ddp_sharded:
        local_target = _ceil_to_multiple(max(1, int(sum(int(s.get("n_train", 0)) for s in train_sessions))), int(batch_size))
        dev = f"cuda:{get_local_rank()}" if torch.cuda.is_available() else "cpu"
        t = torch.tensor([local_target], device=dev, dtype=torch.long)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        target_train_n = int(t.item())
        train_sampler = LocalPadLengthBucketSampler(
            train_ds,
            target_num_samples=target_train_n,
            batch_size=batch_size,
            shuffle=True,
            seed=base_seed,
            bucket_width=length_bucket_width,
        )
        dl_tr = DataLoader(
            dataset=train_ds,
            batch_size=batch_size,
            sampler=train_sampler,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            collate_fn=lambda b: collate_fixedN_padT_continuous(b, n_sub=int(n_sub), deterministic=False, base_seed=base_seed),
            **({"persistent_workers": True, "prefetch_factor": 2} if num_workers > 0 else {}),
        )
    else:
        dl_tr = _mk("train", train_sessions, True, batch_size, False)
    dl_va = _mk("val", val_sessions, False, eval_batch_size, True)
    dl_te = _mk("test", test_sessions, False, eval_batch_size, True)
    setattr(dl_tr, "_already_ddp_sharded", already_ddp_sharded)
    setattr(dl_va, "_already_ddp_sharded", already_ddp_sharded)
    setattr(dl_te, "_already_ddp_sharded", already_ddp_sharded)
    meta["ddp_session_shard"] = bool(already_ddp_sharded)
    if already_ddp_sharded:
        meta["local_rank"] = int(get_rank())
        meta["local_train_sessions"] = int(len(train_sessions))
        meta["local_val_sessions"] = int(len(val_sessions))
        meta["local_test_sessions"] = int(len(test_sessions))
    return dl_tr, dl_va, dl_te, meta

__all__ = [name for name in globals() if not name.startswith('__')]
