# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.decoding.utils import *
from capt_hydra.models.continuous_backbone import *
from capt_hydra.data.behavior import *
from capt_hydra.decoding.heads import *

# ============================================================
# Metrics / eval / train
# ============================================================


def _cast_cached_features_for_head(h: torch.Tensor, head: nn.Module, use_amp: bool) -> torch.Tensor:
    """Avoid dtype mismatches when cached features are saved as bf16/fp16.

    CUDA autocast can safely mix cached bf16/fp16 features with fp32 head
    parameters. On CPU, autocast is disabled in this training code, so einsum
    requires the feature tensor and head parameters to have the same dtype.
    """
    if use_amp or not torch.is_floating_point(h):
        return h
    head_mod = unwrap_ddp(head)
    try:
        ref = next(head_mod.parameters())
    except StopIteration:
        return h
    if h.dtype != ref.dtype:
        return h.to(dtype=ref.dtype)
    return h


def masked_mse_per_channel(pred: torch.Tensor, tgt: torch.Tensor, mask_bt: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mask_f = mask_bt.to(pred.dtype)[:, None, :]
    denom = mask_f.sum().clamp_min(eps)
    return ((pred - tgt) ** 2 * mask_f).sum(dim=(0, 2)) / denom


def masked_mse(pred: torch.Tensor, tgt: torch.Tensor, mask_bt: torch.Tensor) -> torch.Tensor:
    return masked_mse_per_channel(pred, tgt, mask_bt).mean()


def _metric_corr_r2_trial(pred_1d: torch.Tensor, tgt_1d: torch.Tensor, eps: float = 1e-8) -> Tuple[float, float]:
    if pred_1d.numel() < 3:
        return float("nan"), float("nan")
    yp = pred_1d.float()
    yt = tgt_1d.float()
    if float(yt.var(unbiased=False).item()) < 1e-6:
        return float("nan"), float("nan")
    corr = float("nan")
    if float(yp.var(unbiased=False).item()) >= 1e-6:
        xc = yp - yp.mean()
        yc = yt - yt.mean()
        denom = (xc.std(unbiased=False) * yc.std(unbiased=False)).clamp_min(eps)
        corr = float(((xc * yc).mean() / denom).item())
    ss_res = ((yt - yp) ** 2).sum()
    ss_tot = ((yt - yt.mean()) ** 2).sum()
    r2 = float((1.0 - ss_res / ss_tot.clamp_min(eps)).item())
    return corr, r2


@torch.no_grad()
def eval_per_session(
    backbone: PatchContinuousAxialAR,
    head: nn.Module,
    dl: Optional[DataLoader],
    device: str,
    tag: str,
    n_sessions: int,
    behavior_names: Sequence[str],
    max_batches: int = -1,
    print_each_session: bool = False,
    print_limit_sessions: int = -1,
) -> Dict[str, Any]:
    if dl is None:
        return {"micro": {}, "macro": {}, "per_session": [], "elapsed_s": 0.0}
    t0 = time.time()
    backbone.eval()
    head.eval()
    head_mod = unwrap_ddp(head)
    C = int(getattr(head_mod, "C", len(behavior_names)))
    S = int(n_sessions)
    frame_sse_SC = torch.zeros((S, C), device=device, dtype=torch.float64)
    frame_cnt_S = torch.zeros((S,), device=device, dtype=torch.float64)
    trial_mse_sum_SC = torch.zeros((S, C), device=device, dtype=torch.float64)
    trial_cnt_S = torch.zeros((S,), device=device, dtype=torch.float64)
    corr_sum_SC = torch.zeros((S, C), device=device, dtype=torch.float64)
    corr_cnt_SC = torch.zeros((S, C), device=device, dtype=torch.float64)
    r2_sum_SC = torch.zeros((S, C), device=device, dtype=torch.float64)
    r2_cnt_SC = torch.zeros((S, C), device=device, dtype=torch.float64)
    batch_cnt_S = torch.zeros((S,), device=device, dtype=torch.float64)

    for step, batch in enumerate(dl):
        if int(max_batches) > 0 and step >= int(max_batches):
            break
        use_cached = "hBNTD" in batch
        if use_cached:
            h = batch["hBNTD"].to(device, non_blocking=True)
            neuron_idsBN = batch["neuron_idsBN"].to(device, non_blocking=True).long()
            lengths = batch["lengths"].to(device, non_blocking=True).long()
            session_idB = batch["session_idB"].to(device, non_blocking=True).long()
        else:
            xBNT = batch["xBNT"]
            lengths = batch["lengths"]
            session_idB = batch["session_idB"]
            neuron_offset = int(batch["neuron_offset"][0].item())
            h, _p_lengths, neuron_idsBN = backbone_encode_continuous_patches(backbone, xBNT, lengths, session_idB, neuron_offset, device)
            lengths = lengths.to(device, non_blocking=True).long()
            session_idB = session_idB.to(device, non_blocking=True).long()
        use_amp = str(device).startswith("cuda")
        h = _cast_cached_features_for_head(h, head, use_amp)
        amp_dtype = h.dtype if h.dtype in (torch.float16, torch.bfloat16) else (torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            pred = head(h, neuron_idsBN)
        pred = pred.float()
        tgt = batch["behBCT"].to(device, non_blocking=True).float()
        beh_lengths = batch["beh_lengths"].to(device, non_blocking=True).long()
        Tuse = min(int(pred.shape[-1]), int(tgt.shape[-1]))
        pred = pred[:, :, :Tuse]
        tgt = tgt[:, :, :Tuse]
        mask = torch.arange(Tuse, device=device).unsqueeze(0) < beh_lengths.reshape(-1, 1).clamp_max(Tuse)
        B = int(pred.shape[0])
        sid = int(session_idB[0].item())
        if sid < 0 or sid >= S:
            raise ValueError(f"session id out of range: sid={sid}, S={S}")
        se = (pred - tgt) ** 2
        mask_f = mask.to(pred.dtype)
        sse_c = (se * mask_f[:, None, :]).sum(dim=(0, 2)).double()
        n_frames = mask_f.sum().double()
        frame_sse_SC[sid] += sse_c
        frame_cnt_S[sid] += n_frames
        denom_trial = mask_f.sum(dim=1).clamp_min(1.0)
        sse_bc = (se * mask_f[:, None, :]).sum(dim=2)
        mse_bc = (sse_bc / denom_trial[:, None]).double()
        trial_mse_sum_SC[sid] += mse_bc.sum(dim=0)
        trial_cnt_S[sid] += float(B)
        for b in range(B):
            mb = mask[b]
            if int(mb.sum().item()) < 3:
                continue
            for c in range(C):
                corr, r2 = _metric_corr_r2_trial(pred[b, c, mb], tgt[b, c, mb])
                if np.isfinite(corr):
                    corr_sum_SC[sid, c] += float(corr)
                    corr_cnt_SC[sid, c] += 1.0
                if np.isfinite(r2):
                    r2_sum_SC[sid, c] += float(r2)
                    r2_cnt_SC[sid, c] += 1.0
        batch_cnt_S[sid] += 1.0

    if ddp_is_initialized():
        for t in (frame_sse_SC, frame_cnt_S, trial_mse_sum_SC, trial_cnt_S,
                  corr_sum_SC, corr_cnt_SC, r2_sum_SC, r2_cnt_SC, batch_cnt_S):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
    elapsed = ddp_max_float(time.time() - t0, device=device)
    if not is_main_process():
        return {"micro": {}, "macro": {}, "per_session": [], "elapsed_s": float(elapsed)}

    total_frame_count = float(frame_cnt_S.sum().item())
    total_trial_count = float(trial_cnt_S.sum().item())
    if total_frame_count <= 0.0 or total_trial_count <= 0.0:
        nan_c = [float("nan")] * C
        ddp_print(f"[{tag}] no valid trials/frames evaluated; returning NaN metrics.")
        return {
            "micro": {
                "mse": float("nan"),
                "mse_c": nan_c,
                "mse_trial": float("nan"),
                "mse_trial_c": nan_c,
                "corr": nan_c,
                "r2": nan_c,
            },
            "macro": {
                "mse": float("nan"),
                "mse_c": nan_c,
                "mse_trial": float("nan"),
                "mse_trial_c": nan_c,
                "corr": nan_c,
                "r2": nan_c,
            },
            "per_session": [],
            "behavior_names": list(behavior_names),
            "elapsed_s": float(elapsed),
        }

    valid = (trial_cnt_S > 0) & (frame_cnt_S > 0)
    mse_frame_SC = frame_sse_SC / frame_cnt_S.clamp_min(1.0)[:, None]
    mse_trial_SC = trial_mse_sum_SC / trial_cnt_S.clamp_min(1.0)[:, None]
    corr_SC = torch.where(corr_cnt_SC > 0, corr_sum_SC / corr_cnt_SC.clamp_min(1.0), torch.full_like(corr_sum_SC, float("nan")))
    r2_SC = torch.where(r2_cnt_SC > 0, r2_sum_SC / r2_cnt_SC.clamp_min(1.0), torch.full_like(r2_sum_SC, float("nan")))

    total_frames = frame_cnt_S.sum().clamp_min(1.0)
    total_trials = trial_cnt_S.sum().clamp_min(1.0)
    micro_mse_c = (frame_sse_SC.sum(dim=0) / total_frames).tolist()
    micro_mse = float(np.mean(micro_mse_c))
    micro_mse_trial_c = (trial_mse_sum_SC.sum(dim=0) / total_trials).tolist()
    micro_mse_trial = float(np.mean(micro_mse_trial_c))
    micro_corr = (corr_sum_SC.sum(dim=0) / corr_cnt_SC.sum(dim=0).clamp_min(1.0)).tolist()
    micro_r2 = (r2_sum_SC.sum(dim=0) / r2_cnt_SC.sum(dim=0).clamp_min(1.0)).tolist()

    if bool(valid.any().item()):
        macro_mse_c = mse_frame_SC[valid].mean(dim=0).tolist()
        macro_mse = float(np.mean(macro_mse_c))
        macro_mse_trial_c = mse_trial_SC[valid].mean(dim=0).tolist()
        macro_mse_trial = float(np.mean(macro_mse_trial_c))
        macro_corr = torch.nanmean(corr_SC[valid], dim=0).tolist()
        macro_r2 = torch.nanmean(r2_SC[valid], dim=0).tolist()
    else:
        macro_mse_c = [float("nan")] * C
        macro_mse = float("nan")
        macro_mse_trial_c = [float("nan")] * C
        macro_mse_trial = float("nan")
        macro_corr = [float("nan")] * C
        macro_r2 = [float("nan")] * C

    def fmt(xs: Sequence[float], n: int = 4) -> List[str]:
        return [f"{float(x):.{n}f}" if np.isfinite(float(x)) else "nan" for x in xs]

    ddp_print(
        f"[{tag}] time={elapsed:.2f}s MICRO "
        f"mse_frame={micro_mse:.6g} mse_trial={micro_mse_trial:.6g} "
        f"corr={fmt(micro_corr)} r2={fmt(micro_r2)}"
    )
    ddp_print(
        f"[{tag}] time={elapsed:.2f}s MACRO "
        f"mse_frame={macro_mse:.6g} mse_trial={macro_mse_trial:.6g} "
        f"corr={fmt(macro_corr)} r2={fmt(macro_r2)}"
    )

    per_session = []
    sids = torch.where(valid)[0].tolist()
    if int(print_limit_sessions) >= 0:
        sids = sids[:int(print_limit_sessions)]
    for sid in sids:
        row = {
            "session_id": int(sid),
            "n_trials": int(trial_cnt_S[sid].item()),
            "n_batches": int(batch_cnt_S[sid].item()),
            "mse_frame": float(torch.mean(mse_frame_SC[sid]).item()),
            "mse_frame_c": [float(x) for x in mse_frame_SC[sid].tolist()],
            "mse_trial": float(torch.mean(mse_trial_SC[sid]).item()),
            "mse_trial_c": [float(x) for x in mse_trial_SC[sid].tolist()],
            "corr": [float(x) for x in corr_SC[sid].tolist()],
            "r2": [float(x) for x in r2_SC[sid].tolist()],
        }
        per_session.append(row)
        if print_each_session:
            ddp_print(
                f"  - sid={sid:03d} n_trials={row['n_trials']:4d} "
                f"mse_frame={row['mse_frame']:.6g} corr={fmt(row['corr'])} r2={fmt(row['r2'])}"
            )

    return {
        "micro": {
            "mse": micro_mse,
            "mse_c": micro_mse_c,
            "mse_trial": micro_mse_trial,
            "mse_trial_c": micro_mse_trial_c,
            "corr": micro_corr,
            "r2": micro_r2,
        },
        "macro": {
            "mse": macro_mse,
            "mse_c": macro_mse_c,
            "mse_trial": macro_mse_trial,
            "mse_trial_c": macro_mse_trial_c,
            "corr": macro_corr,
            "r2": macro_r2,
        },
        "per_session": per_session,
        "behavior_names": list(behavior_names),
        "elapsed_s": float(elapsed),
    }


def cosine_with_warmup(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.0):
    warmup_steps = max(1, int(warmup_steps))
    total_steps = max(1, int(total_steps))
    min_lr_ratio = max(0.0, min(1.0, float(min_lr_ratio)))

    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = max(0.0, min(1.0, progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_head_checkpoint(path: str, head: nn.Module, epoch: int, val_mse: float, args: argparse.Namespace, meta: Dict[str, Any], extra: Optional[dict] = None) -> None:
    _safe_makedirs(os.path.dirname(path))
    torch.save({
        "head": unwrap_ddp(head).state_dict(),
        "epoch": int(epoch),
        "val_mse": float(val_mse),
        "args": vars(args),
        "meta": meta,
        "head_type": str(getattr(unwrap_ddp(head), "head_type", "continuous_nonlinear_gated_lowrank_global_neuron")),
        "extra": {} if extra is None else extra,
    }, path)


def train_head_phase(
    phase_name: str,
    backbone: PatchContinuousAxialAR,
    head: nn.Module,
    dl_tr: DataLoader,
    dl_va: Optional[DataLoader],
    dl_te: Optional[DataLoader],
    device: str,
    n_sessions: int,
    behavior_names: Sequence[str],
    lr: float,
    min_lr: float,
    weight_decay: float,
    epochs: int,
    warmup_frac: float,
    grad_clip: float,
    ft_mode: str,
    freeze_neuron_ids: Optional[torch.Tensor],
    save_dir: str,
    args: argparse.Namespace,
    meta: Dict[str, Any],
    eval_every_epochs: int = 1,
    do_test_during_train: int = 0,
    max_eval_batches: int = -1,
    print_each_session: bool = False,
    print_limit_sessions: int = -1,
) -> nn.Module:
    assert ft_mode in ("all", "newrows")
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    head_mod = unwrap_ddp(head)
    for p in head_mod.parameters():
        p.requires_grad_(False)
    if ft_mode == "all":
        for p in head_mod.parameters():
            p.requires_grad_(True)
        if hasattr(head_mod, "B"):
            non_b_params = [p for n, p in head_mod.named_parameters() if p.requires_grad and n != "B"]
            param_groups = []
            if non_b_params:
                param_groups.append({"params": non_b_params, "weight_decay": float(weight_decay)})
            param_groups.append({"params": [head_mod.B], "weight_decay": 0.0})
        else:
            param_groups = [{"params": [p for p in head_mod.parameters() if p.requires_grad], "weight_decay": float(weight_decay)}]
    else:
        if not hasattr(head_mod, "B"):
            raise ValueError("ft_mode='newrows' requires the per_neuron_b head with a free B table. Use --ft_mode all for --head_type neuron_mlp.")
        head_mod.B.requires_grad_(True)
        param_groups = [{"params": [head_mod.B], "weight_decay": 0.0}]
    trainable = [p for p in head_mod.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable head parameters")
    opt = torch.optim.AdamW(param_groups, lr=float(lr))
    total_steps = max(1, int(len(dl_tr)) * int(max(1, epochs)))
    warmup_steps = int(total_steps * float(warmup_frac))
    min_lr_ratio = float(min_lr) / max(1e-12, float(lr))
    sched = cosine_with_warmup(opt, warmup_steps, total_steps, min_lr_ratio=min_lr_ratio)
    use_amp = str(device).startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16)) if hasattr(torch, "amp") else torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))
    freeze_idx = freeze_neuron_ids.to(device).long() if (ft_mode == "newrows" and freeze_neuron_ids is not None) else None
    best_val = float("inf")
    _safe_makedirs(save_dir)

    for ep in range(1, int(epochs) + 1):
        if hasattr(getattr(dl_tr, "batch_sampler", None), "set_epoch"):
            dl_tr.batch_sampler.set_epoch(ep)
        head.train()
        loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        loss_cnt = torch.zeros((), device=device, dtype=torch.float64)
        t0 = time.time()
        for batch in dl_tr:
            opt.zero_grad(set_to_none=True)
            use_cached = "hBNTD" in batch
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                if use_cached:
                    h = batch["hBNTD"].to(device, non_blocking=True)
                    neuron_idsBN = batch["neuron_idsBN"].to(device, non_blocking=True).long()
                    lengths = batch["lengths"].to(device, non_blocking=True).long()
                else:
                    xBNT = batch["xBNT"]
                    lengths = batch["lengths"]
                    session_idB = batch["session_idB"]
                    neuron_offset = int(batch["neuron_offset"][0].item())
                    h, _p_lengths, neuron_idsBN = backbone_encode_continuous_patches(backbone, xBNT, lengths, session_idB, neuron_offset, device)
                    lengths = lengths.to(device, non_blocking=True).long()
                h = _cast_cached_features_for_head(h, head, use_amp)
                pred = head(h, neuron_idsBN)
                tgt = batch["behBCT"].to(device, non_blocking=True).float()
                Tuse = min(int(pred.shape[-1]), int(tgt.shape[-1]))
                pred = pred[:, :, :Tuse]
                tgt = tgt[:, :, :Tuse]
                mask = torch.arange(Tuse, device=device).unsqueeze(0) < lengths.reshape(-1, 1).clamp_max(Tuse)
                loss = masked_mse(pred, tgt, mask)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                if freeze_idx is not None and hasattr(head_mod, "B") and head_mod.B.grad is not None:
                    head_mod.B.grad.index_fill_(1, freeze_idx, 0.0)
                if float(grad_clip) > 0:
                    torch.nn.utils.clip_grad_norm_(trainable, float(grad_clip))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if freeze_idx is not None and hasattr(head_mod, "B") and head_mod.B.grad is not None:
                    head_mod.B.grad.index_fill_(1, freeze_idx, 0.0)
                if float(grad_clip) > 0:
                    torch.nn.utils.clip_grad_norm_(trainable, float(grad_clip))
                opt.step()
            sched.step()
            loss_sum += loss.detach().double()
            loss_cnt += 1.0
        if ddp_is_initialized():
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(loss_cnt, op=dist.ReduceOp.SUM)
        train_mse = float((loss_sum / loss_cnt.clamp_min(1.0)).item())
        train_time = ddp_max_float(time.time() - t0, device=device)
        lr_now = float(opt.param_groups[0]["lr"])
        do_eval = int(eval_every_epochs) > 0 and (ep == 1 or ep == int(epochs) or ep % int(eval_every_epochs) == 0)
        val_mse = float("inf")
        if do_eval:
            val_stats = eval_per_session(
                backbone, head, dl_va, device, f"{phase_name}/VAL/EP{ep:03d}",
                n_sessions=n_sessions, behavior_names=behavior_names,
                max_batches=max_eval_batches, print_each_session=print_each_session,
                print_limit_sessions=print_limit_sessions,
            )
            if is_main_process():
                val_mse = float(val_stats.get("micro", {}).get("mse", float("inf")))
            if int(do_test_during_train) == 1:
                _ = eval_per_session(
                    backbone, head, dl_te, device, f"{phase_name}/TEST/EP{ep:03d}",
                    n_sessions=n_sessions, behavior_names=behavior_names,
                    max_batches=max_eval_batches, print_each_session=print_each_session,
                    print_limit_sessions=print_limit_sessions,
                )
            ddp_print(f"[{phase_name}] EP{ep:03d} lr={lr_now:.3e} train_mse={train_mse:.6g} train_time={train_time:.2f}s val_mse={val_mse:.6g}")
            if is_main_process():
                save_head_checkpoint(os.path.join(save_dir, f"last_{phase_name.lower()}.pt"), head, ep, val_mse, args, meta)
                if np.isfinite(val_mse) and val_mse < best_val:
                    best_val = val_mse
                    save_head_checkpoint(os.path.join(save_dir, f"best_{phase_name.lower()}.pt"), head, ep, val_mse, args, meta, extra={"val_stats": val_stats})
        else:
            ddp_print(f"[{phase_name}] EP{ep:03d} lr={lr_now:.3e} train_mse={train_mse:.6g} train_time={train_time:.2f}s")
    return head

__all__ = [name for name in globals() if not name.startswith('__')]
