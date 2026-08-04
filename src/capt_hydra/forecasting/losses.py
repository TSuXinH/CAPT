# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.models.continuous_backbone import *

# =========================
# Continuous losses / corruptions
# =========================

def maybe_random_crop(x_bnt: torch.Tensor, lengths: torch.Tensor, crop_T: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if crop_T <= 0:
        return x_bnt, lengths
    b, n, t = x_bnt.shape
    if crop_T >= t and int(lengths.max().item()) <= crop_T:
        return x_bnt, lengths
    crop_T = int(crop_T)
    out = torch.zeros((b, n, crop_T), dtype=x_bnt.dtype, device=x_bnt.device)
    new_lengths = torch.zeros((b,), dtype=lengths.dtype, device=lengths.device)
    for bi in range(b):
        Li = int(lengths[bi].item())
        if Li <= crop_T:
            out[bi, :, :Li] = x_bnt[bi, :, :Li]
            new_lengths[bi] = Li
        else:
            start = int(torch.randint(0, Li - crop_T + 1, (1,), device=x_bnt.device).item())
            out[bi] = x_bnt[bi, :, start:start + crop_T]
            new_lengths[bi] = crop_T
    return out, new_lengths


def compute_ss_prob(epoch: int, total_epochs: int, start_prob: float, end_prob: float) -> float:
    if total_epochs <= 1:
        return float(end_prob)
    alpha = float(epoch - 1) / float(total_epochs - 1)
    return float(start_prob + (end_prob - start_prob) * alpha)


def raw_patch_to_target_patch(target_raw: torch.Tensor, prev_raw: torch.Tensor, predict_mode: str) -> torch.Tensor:
    if target_raw.shape[:-1] != prev_raw.shape:
        raise ValueError(f"target_raw.shape[:-1]={target_raw.shape[:-1]} must match prev_raw.shape={prev_raw.shape}")
    if predict_mode == "raw":
        return target_raw
    if predict_mode == "delta":
        prev_seq = torch.cat([prev_raw.unsqueeze(-1), target_raw[..., :-1]], dim=-1)
        return target_raw - prev_seq
    raise ValueError(f"Unsupported predict_mode={predict_mode}")


def model_patch_to_raw_patch(pred_patch: torch.Tensor, prev_raw: torch.Tensor, predict_mode: str) -> torch.Tensor:
    if pred_patch.shape[:-1] != prev_raw.shape:
        raise ValueError(f"pred_patch.shape[:-1]={pred_patch.shape[:-1]} must match prev_raw.shape={prev_raw.shape}")
    if predict_mode == "raw":
        return pred_patch
    if predict_mode == "delta":
        return prev_raw.unsqueeze(-1) + torch.cumsum(pred_patch, dim=-1)
    raise ValueError(f"Unsupported predict_mode={predict_mode}")


def gaussian_nll_loss(pred_mean: torch.Tensor, pred_logvar: torch.Tensor, target: torch.Tensor, min_logvar: float, max_logvar: float) -> torch.Tensor:
    # Keep loss math in fp32 even when model forward uses AMP.
    pred_mean = pred_mean.float()
    pred_logvar = pred_logvar.float()
    target = target.float()
    logvar = pred_logvar.clamp(min=min_logvar, max=max_logvar)
    inv_var = torch.exp(-logvar)
    nll = 0.5 * (logvar + (target - pred_mean).pow(2) * inv_var)
    return nll.mean()


def point_loss(pred_mean: torch.Tensor, pred_logvar: Optional[torch.Tensor], target: torch.Tensor, loss_type: str, min_logvar: float, max_logvar: float) -> torch.Tensor:
    # Keep loss math in fp32 even when model forward uses AMP.
    if loss_type == "mse":
        return F.mse_loss(pred_mean.float(), target.float(), reduction="mean")
    if loss_type == "gaussian_nll":
        if pred_logvar is None:
            raise ValueError("Gaussian NLL requested but pred_logvar is None")
        return gaussian_nll_loss(pred_mean, pred_logvar, target, min_logvar, max_logvar)
    raise ValueError(f"Unsupported loss_type={loss_type}")


@torch.no_grad()
def apply_temporal_neighborhood_replacement_patch(base_next_bnl: torch.Tensor, history_bnt: torch.Tensor, nr_prob: float, nr_radius: int) -> torch.Tensor:
    if nr_prob <= 0.0 or nr_radius <= 0 or history_bnt.size(-1) == 0:
        return base_next_bnl
    b, n, l = base_next_bnl.shape
    device = base_next_bnl.device
    hist_len = history_bnt.size(-1)
    start = max(0, hist_len - int(nr_radius))
    mask = torch.rand(b, n, l, device=device) < nr_prob
    if not bool(mask.any()):
        return base_next_bnl
    donor_t = torch.randint(start, hist_len, (b, n, l), device=device)
    donors = history_bnt.gather(2, donor_t)
    return torch.where(mask, donors, base_next_bnl)


@torch.no_grad()
def apply_feed_corruptions_patch(
    base_next_raw_bnl: torch.Tensor,
    history_bnt: torch.Tensor,
    nr_prob: float,
    nr_radius: int,
    nr_weight: float,
    gauss_raw_std: float,
    gauss_raw_weight: float,
    gauss_delta_std: float,
    gauss_delta_weight: float,
) -> torch.Tensor:
    out = base_next_raw_bnl
    if nr_weight > 0.0 and nr_prob > 0.0 and nr_radius > 0 and history_bnt.size(-1) > 0:
        nr_candidate = apply_temporal_neighborhood_replacement_patch(out, history_bnt, nr_prob, nr_radius)
        out = (1.0 - nr_weight) * out + nr_weight * nr_candidate
    if gauss_raw_weight != 0.0 and gauss_raw_std > 0.0:
        eps_raw = torch.randn_like(out) * float(gauss_raw_std)
        out = out + float(gauss_raw_weight) * eps_raw
    if gauss_delta_weight != 0.0 and gauss_delta_std > 0.0 and history_bnt.size(-1) > 0:
        prev = history_bnt[:, :, -1].unsqueeze(-1)
        delta = out - prev
        eps_delta = torch.randn_like(delta) * float(gauss_delta_std)
        delta = delta + float(gauss_delta_weight) * eps_delta
        out = prev + delta
    return out


def mean_corr_from_arrays(gt_nt: np.ndarray, pred_nt: np.ndarray) -> float:
    vals = []
    for x, y in zip(gt_nt, pred_nt):
        if x.size < 2 or y.size < 2:
            continue
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            continue
        if float(np.var(x)) <= 1e-12 or float(np.var(y)) <= 1e-12:
            continue
        vals.append(float(np.corrcoef(x, y)[0, 1]))
    return float(np.mean(vals)) if len(vals) > 0 else float("nan")

__all__ = [name for name in globals() if not name.startswith('__')]
