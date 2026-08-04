# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.forecasting.utils import *
from capt_hydra.data.continuous import *
from capt_hydra.models.continuous_backbone import *
from capt_hydra.forecasting.losses import *
from capt_hydra.forecasting.ema import *
from capt_hydra.forecasting.checkpoint import *

# =========================
# Continuous training / eval
# =========================


def _masked_point_loss_sum(
    pred_mean: torch.Tensor,
    pred_logvar: Optional[torch.Tensor],
    target: torch.Tensor,
    mask: torch.Tensor,
    loss_type: str,
    min_logvar: float,
    max_logvar: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return summed point loss and valid element count for masked teacher forcing."""
    mask_f = mask.to(dtype=torch.float32, device=pred_mean.device)
    valid_count = mask_f.sum().clamp_min(1.0)
    if loss_type == "mse":
        loss_elem = (pred_mean.float() - target.float()).pow(2)
    elif loss_type == "gaussian_nll":
        if pred_logvar is None:
            raise ValueError("Gaussian NLL requested but pred_logvar is None")
        logvar = pred_logvar.float().clamp(min=min_logvar, max=max_logvar)
        inv_var = torch.exp(-logvar)
        loss_elem = 0.5 * (logvar + (target.float() - pred_mean.float()).pow(2) * inv_var)
    else:
        raise ValueError(f"Unsupported loss_type={loss_type}")
    return (loss_elem * mask_f).sum(), valid_count


@torch.no_grad()
def _make_pseudo_ss_patch_mask(
    shape_bnpl: Tuple[int, int, int, int],
    valid_patch_mask_bp: torch.Tensor,
    ss_granularity: str,
    ss_block_patches: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a 0328-style contiguous replacement mask over input patches.

    The first input patch is kept clean, because there is no previous model
    prediction that can replace it. For trial granularity, one contiguous block
    is shared by all neurons in a trial. For neuron granularity, each neuron can
    have its own contiguous block.
    """
    b, n, p, l = shape_bnpl
    mask = torch.zeros((b, n, p, 1), dtype=torch.bool, device=device)
    if p <= 1:
        return mask.expand(b, n, p, l)
    valid_patch_mask_bp = valid_patch_mask_bp.to(device=device, dtype=torch.bool)
    block = max(1, int(ss_block_patches))
    if ss_granularity == "trial":
        for bi in range(b):
            valid_idx = torch.nonzero(valid_patch_mask_bp[bi], as_tuple=False).flatten()
            valid_idx = valid_idx[valid_idx > 0]
            if valid_idx.numel() == 0:
                continue
            lo = int(valid_idx.min().item())
            hi = int(valid_idx.max().item())
            cur_block = min(block, hi - lo + 1)
            start = lo if hi - lo + 1 == cur_block else int(torch.randint(lo, hi - cur_block + 2, (1,), device=device).item())
            mask[bi, :, start:start + cur_block, :] = True
    elif ss_granularity == "neuron":
        for bi in range(b):
            valid_idx = torch.nonzero(valid_patch_mask_bp[bi], as_tuple=False).flatten()
            valid_idx = valid_idx[valid_idx > 0]
            if valid_idx.numel() == 0:
                continue
            lo = int(valid_idx.min().item())
            hi = int(valid_idx.max().item())
            cur_block = min(block, hi - lo + 1)
            starts = torch.randint(lo, hi - cur_block + 2, (n,), device=device) if hi - lo + 1 > cur_block else torch.full((n,), lo, device=device, dtype=torch.long)
            for ni in range(n):
                s = int(starts[ni].item())
                mask[bi, ni, s:s + cur_block, :] = True
    else:
        raise ValueError(f"Unsupported ss_granularity={ss_granularity}")
    mask = mask & valid_patch_mask_bp[:, None, :, None]
    mask[:, :, 0, :] = False
    return mask.expand(b, n, p, l)


@torch.no_grad()
def _apply_teacher_forcing_input_corruptions(
    input_raw_bnt: torch.Tensor,
    clean_input_raw_bnt: torch.Tensor,
    patch_len: int,
    valid_time_mask_bt: torch.Tensor,
    nr_prob: float,
    nr_radius: int,
    nr_weight: float,
    gauss_raw_std: float,
    gauss_raw_weight: float,
    gauss_delta_std: float,
    gauss_delta_weight: float,
) -> torch.Tensor:
    """Apply the old feed corruption idea to a parallel teacher-forced input.

    This keeps the original augmentation knobs alive after removing the
    per-patch rollout loop: non-first-patch input samples can be replaced by
    nearby past values and/or perturbed by raw/delta Gaussian noise. Invalid
    padded time points are masked out and never used by the loss.
    """
    out = input_raw_bnt.float()
    if (
        (nr_prob <= 0.0 or nr_radius <= 0 or nr_weight <= 0.0)
        and not (gauss_raw_weight != 0.0 and gauss_raw_std > 0.0)
        and not (gauss_delta_weight != 0.0 and gauss_delta_std > 0.0)
    ):
        return out
    b, n, t = out.shape
    device = out.device
    time_idx = torch.arange(t, device=device).view(1, 1, t)
    valid_time = valid_time_mask_bt.to(device=device, dtype=torch.bool).view(b, 1, t)
    mutable = (time_idx >= int(patch_len)) & valid_time

    if nr_weight > 0.0 and nr_prob > 0.0 and nr_radius > 0 and t > 0:
        offsets = torch.randint(1, int(nr_radius) + 1, (b, n, t), device=device)
        donor_t = (time_idx.expand(b, n, t) - offsets).clamp_min(0)
        donors = clean_input_raw_bnt.float().gather(2, donor_t)
        nr_mask = (torch.rand((b, n, t), device=device) < float(nr_prob)) & mutable
        nr_candidate = (1.0 - float(nr_weight)) * out + float(nr_weight) * donors
        out = torch.where(nr_mask, nr_candidate, out)

    if gauss_raw_weight != 0.0 and gauss_raw_std > 0.0:
        eps_raw = torch.randn_like(out) * float(gauss_raw_std)
        out = torch.where(mutable, out + float(gauss_raw_weight) * eps_raw, out)

    if gauss_delta_weight != 0.0 and gauss_delta_std > 0.0:
        prev = torch.cat([clean_input_raw_bnt[:, :, :1], clean_input_raw_bnt[:, :, :-1]], dim=2).float()
        delta = out - prev
        eps_delta = torch.randn_like(delta) * float(gauss_delta_std)
        out_delta = prev + delta + float(gauss_delta_weight) * eps_delta
        out = torch.where(mutable, out_delta, out)
    return out


def autoregressive_train_batch(
    model_run: nn.Module,
    x_bnt: torch.Tensor,
    lengths: torch.Tensor,
    neuron_ids_bn: torch.Tensor,
    session_id_b: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    ss_prob: float,
    ss_granularity: str,
    predict_mode: str,
    loss_type: str,
    min_logvar: float,
    max_logvar: float,
    nr_prob: float,
    nr_radius: int,
    nr_weight: float,
    gauss_raw_std: float,
    gauss_raw_weight: float,
    gauss_delta_std: float,
    gauss_delta_weight: float,
    ss_burnin: int,
    train_context_cap: int,
    warmup_aux_weight: float,
    grad_clip: float,
    rollout_backprop_chunk: int,
    patch_len: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    grad_scaler: Optional[Any],
    ss_block_patches: int = 4,
) -> Optional[Dict[str, float]]:
    """Teacher-forced next-patch training with 0328-style pseudo SS.

    This function intentionally keeps the public name/signature used by the
    training runner, but the inner training objective is no longer closed-loop
    per-patch rollout. Instead, for each batch we predict all next patches in
    parallel. Scheduled sampling is implemented like the discrete 0328 code:
    a no-grad clean forward first predicts next patches, then a contiguous block
    of input patches is replaced by the previous clean prediction before the
    gradient forward. Evaluation remains true autoregressive rollout elsewhere.
    """
    del ss_burnin, train_context_cap, rollout_backprop_chunk  # kept for CLI/checkpoint compatibility
    model_run.train()
    optimizer.zero_grad(set_to_none=True)

    b, n, t_pad = x_bnt.shape
    patch_len = int(patch_len)
    aligned_lengths = (lengths // patch_len) * patch_len
    valid_trial_mask = aligned_lengths >= (2 * patch_len)
    local_has_valid = bool(valid_trial_mask.any().item())
    ddp_active = _dist_avail_and_initialized()
    if ddp_active:
        valid_flag = torch.tensor([1 if local_has_valid else 0], device=x_bnt.device, dtype=torch.int32)
        dist.all_reduce(valid_flag, op=dist.ReduceOp.MIN)
        if int(valid_flag.item()) == 0:
            return None
    elif not local_has_valid:
        return None

    l_max = int(aligned_lengths[valid_trial_mask].max().item())
    l_max = min(l_max, (int(t_pad) // patch_len) * patch_len)
    if l_max < 2 * patch_len:
        return None

    # Teacher forcing: input patches 0..K-2 predict target patches 1..K-1.
    x_use = x_bnt[:, :, :l_max].float()
    input_raw = x_use[:, :, :-patch_len].contiguous()      # [B,N,(K-1)*L]
    target_raw = x_use[:, :, patch_len:l_max].contiguous() # [B,N,(K-1)*L]
    input_patches = patchify_history(input_raw, patch_len) # [B,N,P,L]
    target_patches_raw = patchify_history(target_raw, patch_len)
    b, n, p_in, l_patch = input_patches.shape
    prev_raw = input_raw[:, :, patch_len - 1::patch_len].contiguous()  # [B,N,P]
    target_patches = raw_patch_to_target_patch(target_patches_raw, prev_raw, predict_mode)

    patch_idx = torch.arange(p_in, device=x_bnt.device).view(1, p_in)
    valid_patch_counts = (aligned_lengths.to(x_bnt.device) // patch_len - 1).clamp_min(0)  # [B]
    valid_patch_mask_bp = patch_idx < valid_patch_counts.view(b, 1)
    valid_mask = valid_patch_mask_bp[:, None, :, None].expand(b, n, p_in, l_patch)
    valid_elem_local = float(valid_mask.sum().item())
    if valid_elem_local <= 0:
        return None

    if ddp_active:
        vc = torch.tensor([valid_elem_local], device=x_bnt.device, dtype=torch.float64)
        dist.all_reduce(vc, op=dist.ReduceOp.SUM)
        global_valid_elem = max(float(vc.item()), 1.0)
        # DDP averages gradients over ranks, so multiply local summed loss by world_size.
        loss_scale = float(get_world_size()) / global_valid_elem
    else:
        global_valid_elem = max(valid_elem_local, 1.0)
        loss_scale = 1.0 / global_valid_elem

    ss_active = bool(ss_prob > 0.0 and random.random() < float(ss_prob) and p_in > 1)
    clean_loss_sum = None
    clean_loss_mean_value = float("nan")
    clean_pred_mean = clean_pred_logvar = None

    if ss_active:
        with torch.no_grad():
            with amp_autocast(str(x_bnt.device), amp_enabled, amp_dtype):
                clean_pred_mean, clean_pred_logvar = model_run(
                    input_raw,
                    neuron_ids_bn,
                    session_id_b,
                    return_full=True,
                )
        # Convert predictions for target patches back to raw patches, then shift
        # them by one patch so they can replace input patches, exactly analogous
        # to pred_prev = [first_input, pred_all[:-1]] in the discrete 0328 code.
        pred_target_raw = model_patch_to_raw_patch(clean_pred_mean.detach().float(), prev_raw.float(), predict_mode)
        pred_prev_input_patches = torch.cat(
            [input_patches[:, :, :1, :].float(), pred_target_raw[:, :, :-1, :]],
            dim=2,
        )
        ss_mask = _make_pseudo_ss_patch_mask(
            shape_bnpl=(b, n, p_in, l_patch),
            valid_patch_mask_bp=valid_patch_mask_bp,
            ss_granularity=ss_granularity,
            ss_block_patches=int(ss_block_patches),
            device=x_bnt.device,
        )
        input_used_patches = torch.where(ss_mask, pred_prev_input_patches, input_patches.float())
        input_used = input_used_patches.reshape(b, n, p_in * l_patch).contiguous()
    else:
        input_used = input_raw.float()

    # Keep the original feed-corruption knobs active in the new parallel input.
    valid_time_mask_bt = torch.arange(input_used.shape[-1], device=x_bnt.device).view(1, -1) < (aligned_lengths.to(x_bnt.device) - patch_len).clamp_min(0).view(b, 1)
    input_used = _apply_teacher_forcing_input_corruptions(
        input_used,
        input_raw.float(),
        patch_len=patch_len,
        valid_time_mask_bt=valid_time_mask_bt,
        nr_prob=nr_prob,
        nr_radius=nr_radius,
        nr_weight=nr_weight,
        gauss_raw_std=gauss_raw_std,
        gauss_raw_weight=gauss_raw_weight,
        gauss_delta_std=gauss_delta_std,
        gauss_delta_weight=gauss_delta_weight,
    )

    with amp_autocast(str(x_bnt.device), amp_enabled, amp_dtype):
        pred_mean, pred_logvar = model_run(
            input_used,
            neuron_ids_bn,
            session_id_b,
            return_full=True,
        )
        main_loss_sum, valid_count = _masked_point_loss_sum(
            pred_mean,
            pred_logvar,
            target_patches,
            valid_mask,
            loss_type,
            min_logvar,
            max_logvar,
        )
        total_loss_sum = main_loss_sum
        if ss_active and warmup_aux_weight > 0.0:
            # Auxiliary clean-input teacher-forcing loss. This preserves the old
            # warmup_aux_weight knob without reintroducing rollout training.
            clean_pred_mean_for_loss, clean_pred_logvar_for_loss = model_run(
                input_raw,
                neuron_ids_bn,
                session_id_b,
                return_full=True,
            )
            clean_loss_sum, _ = _masked_point_loss_sum(
                clean_pred_mean_for_loss,
                clean_pred_logvar_for_loss,
                target_patches,
                valid_mask,
                loss_type,
                min_logvar,
                max_logvar,
            )
            total_loss_sum = total_loss_sum + float(warmup_aux_weight) * clean_loss_sum

    loss_for_backward = total_loss_sum * float(loss_scale)
    backward_maybe_scaled(loss_for_backward, grad_scaler)
    optimizer_did_step = optimizer_step_maybe_scaled(optimizer, grad_scaler, model_run, grad_clip)
    if optimizer_did_step:
        scheduler.step()

    main_loss_mean = float((main_loss_sum.detach() / valid_count.detach().clamp_min(1.0)).item())
    if clean_loss_sum is not None:
        clean_loss_mean_value = float((clean_loss_sum.detach() / valid_count.detach().clamp_min(1.0)).item())
    total_loss_mean = main_loss_mean
    if np.isfinite(clean_loss_mean_value):
        total_loss_mean = main_loss_mean + float(warmup_aux_weight) * clean_loss_mean_value

    return {
        "loss": float(total_loss_mean),
        "rollout_train_loss": float(main_loss_mean),
        "warmup_aux_loss": float(clean_loss_mean_value),
        "rollout_train_steps": float(valid_elem_local / max(1, n)),
    }


@torch.no_grad()
def rollout_eval_loader(
    model: PatchContinuousAxialAR,
    loader: DataLoader,
    device: str,
    context_len: int,
    rollout_context_cap: int,
    predict_mode: str,
    out_npz_path: Optional[str],
    split_name: str,
    id_offset_neuron: int = 0,
    id_offset_session: int = 0,
    distributed_reduce: bool = True,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    model.eval()
    patch_len = model.cfg.patch_len
    rows: List[Dict[str, Any]] = []
    saved: Dict[str, Any] = {
        "split": np.asarray(split_name),
        "requested_context_len": np.asarray(int(context_len), dtype=np.int64),
        "rollout_context_cap": np.asarray(int(rollout_context_cap), dtype=np.int64),
        "predict_mode": np.asarray(predict_mode),
        "patch_len": np.asarray(int(patch_len), dtype=np.int64),
        "tail_policy": np.asarray("drop_to_multiple_of_patch_len"),
    }
    kept_trial_ids: List[Any] = []
    aligned_context_lens: List[int] = []
    cursor = 0
    mse_list: List[float] = []
    mae_list: List[float] = []
    corr_list: List[float] = []
    corr_24_list: List[float] = []
    sqerr_sum = 0.0
    abserr_sum = 0.0
    point_count = 0
    per_session_sum_mse: Dict[int, float] = {}
    per_session_sum_corr: Dict[int, float] = {}
    per_session_sum_corr_24: Dict[int, float] = {}
    per_session_cnt_mse: Dict[int, int] = {}
    per_session_cnt_corr: Dict[int, int] = {}
    per_session_cnt_corr_24: Dict[int, int] = {}
    per_session_cnt: Dict[int, int] = {}
    for batch in loader:
        x_bnt = to_device_tensor(batch["xBNT"], device)
        lengths = to_device_tensor(batch["lengths"], device)
        neuron_ids_bn = to_device_tensor(batch["neuron_idsBN"], device)
        session_id_b = to_device_tensor(batch["session_idB"], device)
        trial_idx_b = batch["trial_idxB"]
        trial_id_b = batch.get("trial_idB", [""] * x_bnt.shape[0])
        if id_offset_neuron:
            neuron_ids_bn = neuron_ids_bn + int(id_offset_neuron)
        if id_offset_session:
            session_id_b = session_id_b + int(id_offset_session)
        for bi in range(x_bnt.shape[0]):
            x_nt_full = x_bnt[bi:bi + 1, :, :int(lengths[bi].item())]
            total_len_full = int(x_nt_full.shape[-1])
            total_len = (total_len_full // patch_len) * patch_len
            if total_len < 2 * patch_len:
                continue
            x_nt = x_nt_full[:, :, :total_len]
            p = align_history_len(context_len, total_len, patch_len)
            if p < patch_len or p >= total_len:
                continue
            history = x_nt[:, :, :p].clone()
            nids = neuron_ids_bn[bi:bi + 1]
            sid = session_id_b[bi:bi + 1]
            for _target_start in range(p, total_len, patch_len):
                hist_in = history[:, :, -rollout_context_cap:] if rollout_context_cap > 0 else history
                with amp_autocast(str(x_bnt.device), amp_enabled, amp_dtype):
                    pred_patch_mean, _ = model.predict_next_patch(hist_in, nids, session_id_b=sid)
                pred_next_raw = model_patch_to_raw_patch(pred_patch_mean.float(), history[:, :, -1].float(), predict_mode)
                history = torch.cat([history.float(), pred_next_raw.float()], dim=-1)
            pred_nt = history[0].detach().cpu().numpy().astype(np.float32)
            gt_nt = x_nt[0].detach().cpu().numpy().astype(np.float32)
            gt_eval = gt_nt[:, p:]
            pr_eval = pred_nt[:, p:]
            gt_eval_24 = gt_eval[:, :24]
            pr_eval_24 = pr_eval[:, :24]
            mse = float(np.mean(np.square(pr_eval - gt_eval))) if pr_eval.shape[1] > 0 else float("nan")
            mae = float(np.mean(np.abs(pr_eval - gt_eval))) if pr_eval.shape[1] > 0 else float("nan")
            corr = mean_corr_from_arrays(gt_eval, pr_eval) if pr_eval.shape[1] > 0 else float("nan")
            corr_24 = mean_corr_from_arrays(gt_eval_24, pr_eval_24) if pr_eval_24.shape[1] > 0 else float("nan")
            idx = cursor
            saved[f"trial_{idx:05d}"] = pred_nt
            saved[f"gt_trial_{idx:05d}"] = gt_nt
            cur_trial_id = trial_id_b[bi]
            sid_int = int(session_id_b[bi].item())
            rows.append({
                "split": split_name,
                "trial_index": idx,
                "trial_id": cur_trial_id,
                "session_id": sid_int,
                "source_trial_index": int(trial_idx_b[bi].item()),
                "N": int(gt_nt.shape[0]),
                "T_raw": int(total_len_full),
                "T_used": int(total_len),
                "tail_dropped": int(total_len_full - total_len),
                "aligned_context_len": int(p),
                "pred_len": int(total_len - p),
                "mse": mse,
                "mae": mae,
                "corr": corr,
                "corr_24": corr_24,
            })
            mse_list.append(mse)
            mae_list.append(mae)
            corr_list.append(corr)
            corr_24_list.append(corr_24)
            aligned_context_lens.append(int(p))
            kept_trial_ids.append(cur_trial_id)
            if pr_eval.shape[1] > 0:
                sqerr_sum += float(np.square(pr_eval - gt_eval).sum())
                abserr_sum += float(np.abs(pr_eval - gt_eval).sum())
                point_count += int(np.prod(pr_eval.shape))
            if np.isfinite(mse):
                per_session_sum_mse[sid_int] = per_session_sum_mse.get(sid_int, 0.0) + float(mse)
                per_session_cnt_mse[sid_int] = per_session_cnt_mse.get(sid_int, 0) + 1
            if np.isfinite(corr):
                per_session_sum_corr[sid_int] = per_session_sum_corr.get(sid_int, 0.0) + float(corr)
                per_session_cnt_corr[sid_int] = per_session_cnt_corr.get(sid_int, 0) + 1
            if np.isfinite(corr_24):
                per_session_sum_corr_24[sid_int] = per_session_sum_corr_24.get(sid_int, 0.0) + float(corr_24)
                per_session_cnt_corr_24[sid_int] = per_session_cnt_corr_24.get(sid_int, 0) + 1
            per_session_cnt[sid_int] = per_session_cnt.get(sid_int, 0) + 1
            cursor += 1
    mse_arr = np.asarray(mse_list, dtype=np.float64)
    mae_arr = np.asarray(mae_list, dtype=np.float64)
    corr_arr = np.asarray(corr_list, dtype=np.float64)
    corr_24_arr = np.asarray(corr_24_list, dtype=np.float64)
    mse_finite = np.isfinite(mse_arr)
    mae_finite = np.isfinite(mae_arr)
    corr_finite = np.isfinite(corr_arr)
    corr_24_finite = np.isfinite(corr_24_arr)
    mse_sum_local = float(mse_arr[mse_finite].sum()) if mse_arr.size else 0.0
    mae_sum_local = float(mae_arr[mae_finite].sum()) if mae_arr.size else 0.0
    corr_sum_local = float(corr_arr[corr_finite].sum()) if corr_arr.size else 0.0
    corr_24_sum_local = float(corr_24_arr[corr_24_finite].sum()) if corr_24_arr.size else 0.0
    mse_count_local = int(mse_finite.sum())
    mae_count_local = int(mae_finite.sum())
    corr_count_local = int(corr_finite.sum())
    corr_24_count_local = int(corr_24_finite.sum())
    n_rows_local = int(len(mse_list))

    if distributed_reduce and _dist_avail_and_initialized():
        red_device = device if str(device).startswith("cuda") else "cpu"
        vec = torch.tensor([
            float(sqerr_sum),
            float(abserr_sum),
            float(point_count),
            mse_sum_local,
            float(mse_count_local),
            mae_sum_local,
            float(mae_count_local),
            corr_sum_local,
            float(corr_count_local),
            corr_24_sum_local,
            float(corr_24_count_local),
            float(n_rows_local),
        ], device=red_device, dtype=torch.float64)
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        sqerr_sum = float(vec[0].item())
        abserr_sum = float(vec[1].item())
        point_count = int(vec[2].item())
        mse_sum_global = float(vec[3].item())
        mse_count_global = int(vec[4].item())
        mae_sum_global = float(vec[5].item())
        mae_count_global = int(vec[6].item())
        corr_sum_global = float(vec[7].item())
        corr_count_global = int(vec[8].item())
        corr_24_sum_global = float(vec[9].item())
        corr_24_count_global = int(vec[10].item())
        n_rows_global = int(vec[11].item())

        local_session_stats = {
            "sum_mse": per_session_sum_mse,
            "cnt_mse": per_session_cnt_mse,
            "sum_corr": per_session_sum_corr,
            "cnt_corr": per_session_cnt_corr,
            "sum_corr_24": per_session_sum_corr_24,
            "cnt_corr_24": per_session_cnt_corr_24,
            "cnt": per_session_cnt,
        }
        gathered_session_stats = [None for _ in range(get_world_size())]
        dist.all_gather_object(gathered_session_stats, local_session_stats)
        per_session_sum_mse = {}
        per_session_sum_corr = {}
        per_session_sum_corr_24 = {}
        per_session_cnt_mse = {}
        per_session_cnt_corr = {}
        per_session_cnt_corr_24 = {}
        per_session_cnt = {}
        for st in gathered_session_stats:
            if not st:
                continue
            for sid, val in st.get("sum_mse", {}).items():
                sid = int(sid)
                per_session_sum_mse[sid] = per_session_sum_mse.get(sid, 0.0) + float(val)
            for sid, val in st.get("sum_corr", {}).items():
                sid = int(sid)
                per_session_sum_corr[sid] = per_session_sum_corr.get(sid, 0.0) + float(val)
            for sid, val in st.get("sum_corr_24", {}).items():
                sid = int(sid)
                per_session_sum_corr_24[sid] = per_session_sum_corr_24.get(sid, 0.0) + float(val)
            for sid, val in st.get("cnt_mse", {}).items():
                sid = int(sid)
                per_session_cnt_mse[sid] = per_session_cnt_mse.get(sid, 0) + int(val)
            for sid, val in st.get("cnt_corr", {}).items():
                sid = int(sid)
                per_session_cnt_corr[sid] = per_session_cnt_corr.get(sid, 0) + int(val)
            for sid, val in st.get("cnt_corr_24", {}).items():
                sid = int(sid)
                per_session_cnt_corr_24[sid] = per_session_cnt_corr_24.get(sid, 0) + int(val)
            for sid, val in st.get("cnt", {}).items():
                sid = int(sid)
                per_session_cnt[sid] = per_session_cnt.get(sid, 0) + int(val)
    else:
        mse_sum_global = mse_sum_local
        mse_count_global = mse_count_local
        mae_sum_global = mae_sum_local
        mae_count_global = mae_count_local
        corr_sum_global = corr_sum_local
        corr_count_global = corr_count_local
        corr_24_sum_global = corr_24_sum_local
        corr_24_count_global = corr_24_count_local
        n_rows_global = n_rows_local

    # Save local shard outputs on every rank during distributed eval.
    csv_path = None
    local_out_npz_path = None
    npz_path_pattern = None
    if out_npz_path is not None:
        if distributed_reduce and _dist_avail_and_initialized():
            stem, ext = os.path.splitext(out_npz_path)
            local_out_npz_path = f"{stem}.rank{get_rank():02d}{ext}"
            npz_path_pattern = f"{stem}.rank*{ext}"
        else:
            local_out_npz_path = out_npz_path
            npz_path_pattern = out_npz_path

    if local_out_npz_path is not None:
        saved["trial_ids"] = np.asarray(kept_trial_ids)
        saved["aligned_context_lens"] = np.asarray(aligned_context_lens, dtype=np.int64)
        os.makedirs(os.path.dirname(local_out_npz_path) or ".", exist_ok=True)
        np.savez(local_out_npz_path, **saved)
        import csv
        csv_path = os.path.splitext(local_out_npz_path)[0] + "_summary.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=list(rows[0].keys()) if rows else [
                    "split", "trial_index", "trial_id", "session_id", "source_trial_index",
                    "N", "T_raw", "T_used", "tail_dropped", "aligned_context_len",
                    "pred_len", "mse", "mae", "corr", "corr_24"
                ],
            )
            w.writeheader()
            for row in rows:
                w.writerow(row)
    per_session = {}
    for sid, cnt in per_session_cnt.items():
        sid = int(sid)
        if cnt <= 0:
            continue
        cnt_mse = int(per_session_cnt_mse.get(sid, 0))
        cnt_corr = int(per_session_cnt_corr.get(sid, 0))
        cnt_corr_24 = int(per_session_cnt_corr_24.get(sid, 0))
        per_session[sid] = {
            "n_trials": int(cnt),
            "finite_mse_trials": int(cnt_mse),
            "finite_corr_trials": int(cnt_corr),
            "finite_corr_24_trials": int(cnt_corr_24),
            "mse": float(per_session_sum_mse.get(sid, 0.0) / cnt_mse) if cnt_mse > 0 else float("nan"),
            "corr": float(per_session_sum_corr.get(sid, 0.0) / cnt_corr) if cnt_corr > 0 else float("nan"),
            "corr_24": float(per_session_sum_corr_24.get(sid, 0.0) / cnt_corr_24) if cnt_corr_24 > 0 else float("nan"),
        }
    session_mse_vals = [v["mse"] for v in per_session.values() if np.isfinite(v["mse"])]
    session_corr_vals = [v["corr"] for v in per_session.values() if np.isfinite(v["corr"])]
    session_corr_24_vals = [v["corr_24"] for v in per_session.values() if np.isfinite(v["corr_24"])]
    macro_mse = float(np.mean(session_mse_vals)) if session_mse_vals else float("nan")
    macro_corr = float(np.mean(session_corr_vals)) if session_corr_vals else float("nan")
    macro_corr_24 = float(np.mean(session_corr_24_vals)) if session_corr_24_vals else float("nan")
    metrics = {
        "split": split_name,
        "num_trials": int(n_rows_global),
        "mse": float(sqerr_sum / max(1, point_count)) if point_count > 0 else float("nan"),
        "mae": float(abserr_sum / max(1, point_count)) if point_count > 0 else float("nan"),
        "corr": float(corr_sum_global / max(1, corr_count_global)) if corr_count_global > 0 else float("nan"),
        "corr_24": float(corr_24_sum_global / max(1, corr_24_count_global)) if corr_24_count_global > 0 else float("nan"),
        "mse_macro": float(mse_sum_global / max(1, mse_count_global)) if mse_count_global > 0 else float("nan"),
        "mae_macro": float(mae_sum_global / max(1, mae_count_global)) if mae_count_global > 0 else float("nan"),
        "corr_macro": float(corr_sum_global / max(1, corr_count_global)) if corr_count_global > 0 else float("nan"),
        "corr_24_macro": float(corr_24_sum_global / max(1, corr_24_count_global)) if corr_24_count_global > 0 else float("nan"),
        "finite_mse_trials": int(mse_count_global),
        "finite_mae_trials": int(mae_count_global),
        "finite_corr_trials": int(corr_count_global),
        "finite_corr_24_trials": int(corr_24_count_global),
        "session_macro_mse": macro_mse,
        "session_macro_corr": macro_corr,
        "session_macro_corr_24": macro_corr_24,
        "eval_point_count": int(point_count),
        "npz_path": local_out_npz_path,
        "npz_path_pattern": npz_path_pattern,
        "csv_path": csv_path,
        "per_session": per_session,
    }
    if out_npz_path is not None and (not distributed_reduce or is_main_process()):
        with open(os.path.splitext(out_npz_path)[0] + "_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics


def configure_torch_compile_runtime(args: argparse.Namespace) -> None:
    """Runtime guards for torch.compile.

    The current training loop is a dynamic autoregressive DDP graph.  PyTorch's
    DDPOptimizer may split the compiled graph for communication overlap, but in
    this script it can expose SymFloat/SymInt intermediates from the split graph
    and crash during AOTAutograd metadata collection.  Disabling only that DDP
    graph splitter keeps torch.compile enabled while avoiding the observed
    BackendCompilerFailed error.
    """
    if not bool(getattr(args, "compile_model", 0)):
        return
    if _dist_avail_and_initialized() and bool(getattr(args, "compile_disable_ddp_optimizer", 1)):
        try:
            import torch._dynamo
            torch._dynamo.config.optimize_ddp = False
            if is_main_process():
                print("[Accel] torch._dynamo.config.optimize_ddp=False for DDP compile stability.")
        except Exception as exc:
            if is_main_process():
                print(f"[Warn] Could not set torch._dynamo.config.optimize_ddp=False: {exc}")


def maybe_compile_model(model: nn.Module, use_compile: bool, dynamic: bool = True, mode: str = "default") -> nn.Module:
    if not use_compile or not hasattr(torch, "compile"):
        return model
    try:
        kwargs = {"dynamic": bool(dynamic)}
        if mode and str(mode).lower() != "default":
            kwargs["mode"] = str(mode)
        return torch.compile(model, **kwargs)
    except Exception as exc:
        print(f"[Warn] torch.compile failed; fallback to eager. Reason: {exc}")
        return model


def wrap_ddp_model(model: nn.Module, args: argparse.Namespace, find_unused_parameters: bool = False) -> nn.Module:
    static_graph = bool(getattr(args, "ddp_static_graph", 0))
    if static_graph and bool(find_unused_parameters):
        if is_main_process():
            print("[Warn] ddp_static_graph=1 ignores find_unused_parameters; setting find_unused_parameters=False.")
        find_unused_parameters = False
    kwargs = dict(
        device_ids=[get_local_rank()],
        output_device=get_local_rank(),
        broadcast_buffers=False,
        find_unused_parameters=bool(find_unused_parameters),
    )
    if bool(getattr(args, "ddp_gradient_as_bucket_view", 1)):
        kwargs["gradient_as_bucket_view"] = True
    if static_graph:
        kwargs["static_graph"] = True
    try:
        return DDP(model, **kwargs)
    except TypeError as exc:
        # Older PyTorch versions may not support gradient_as_bucket_view/static_graph.
        kwargs.pop("gradient_as_bucket_view", None)
        kwargs.pop("static_graph", None)
        print(f"[Warn] DDP advanced kwargs unsupported; fallback to basic DDP. Reason: {exc}")
        return DDP(model, **kwargs)


def build_adamw_optimizer(
    param_groups: List[Dict[str, Any]],
    lr: float,
    use_fused: bool,
) -> torch.optim.Optimizer:
    if bool(use_fused) and torch.cuda.is_available():
        try:
            return torch.optim.AdamW(param_groups, lr=lr, fused=True)
        except TypeError as exc:
            print(f"[Warn] fused AdamW unsupported; fallback to standard AdamW. Reason: {exc}")
        except RuntimeError as exc:
            print(f"[Warn] fused AdamW failed; fallback to standard AdamW. Reason: {exc}")
    return torch.optim.AdamW(param_groups, lr=lr)

__all__ = [name for name in globals() if not name.startswith('__')]
