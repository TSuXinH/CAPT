# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.forecasting.utils import *
from capt_hydra.models.continuous_backbone import *
from capt_hydra.forecasting.ema import *

# =========================
# Scheduler / ckpt / expansion
# =========================

def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float, base_lr: float, min_lr: float, kind: str):
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    min_lr_ratio = max(0.0, min(1.0, min_lr / max(1e-12, base_lr)))
    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        if kind == "linear":
            return 1.0 - (1.0 - min_lr_ratio) * progress
        if kind == "cosine":
            return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _expand_embedding_(emb: torch.nn.Embedding, new_rows: int, init: str = "normal") -> torch.nn.Embedding:
    if new_rows <= 0:
        return emb
    old_w = emb.weight.data
    old_n, d = old_w.shape
    new_w = old_w.new_empty((old_n + new_rows, d))
    new_w[:old_n] = old_w
    if init == "zeros":
        new_w[old_n:] = 0.0
    elif init == "mean":
        mu = old_w.mean(dim=0, keepdim=True)
        new_w[old_n:] = mu + 0.01 * torch.randn_like(new_w[old_n:])
    else:
        new_w[old_n:] = 0.02 * torch.randn_like(new_w[old_n:])
    emb.weight = torch.nn.Parameter(new_w, requires_grad=emb.weight.requires_grad)
    emb.num_embeddings = old_n + new_rows
    return emb


def expand_embeddings_for_new_sessions(
    model: PatchContinuousAxialAR,
    new_n_sessions: int,
    new_n_neurons: int,
    init_session: str = "mean",
    init_neuron: str = "normal",
    freeze_old: bool = False,
) -> PatchContinuousAxialAR:
    device = model.neuron_emb.weight.device
    old_s = model.session_emb.num_embeddings
    old_n = model.neuron_emb.num_embeddings
    add_s = max(0, int(new_n_sessions) - old_s)
    add_n = max(0, int(new_n_neurons) - old_n)
    if add_s > 0:
        _expand_embedding_(model.session_emb, add_s, init=init_session)
    if add_n > 0:
        _expand_embedding_(model.neuron_emb, add_n, init=init_neuron)
    model.to(device)
    if freeze_old:
        if add_s > 0:
            def hook_s(grad):
                grad[:old_s].zero_()
                return grad
            model.session_emb.weight.register_hook(hook_s)
        if add_n > 0:
            def hook_n(grad):
                grad[:old_n].zero_()
                return grad
            model.neuron_emb.weight.register_hook(hook_n)
    model.cfg.n_sessions = model.session_emb.num_embeddings
    model.cfg.n_neurons = model.neuron_emb.num_embeddings
    return model


def load_ckpt_state_dict(ckpt_path: str, prefer_ema: bool = True):
    raw = torch.load(ckpt_path, map_location="cpu")
    if isinstance(raw, dict) and ("model" in raw):
        sd_raw = raw["model"]
        sd_ema = raw.get("model_ema", None)
        saved_cfg = raw.get("cfg", None)
    else:
        sd_raw = raw
        sd_ema = None
        saved_cfg = None
    sd_raw = maybe_strip_module_prefix(sd_raw)
    sd_ema = maybe_strip_module_prefix(sd_ema) if isinstance(sd_ema, dict) else None
    sd_use = sd_ema if (prefer_ema and sd_ema is not None) else sd_raw
    return raw, sd_use, sd_raw, sd_ema, saved_cfg


def save_checkpoint(
    ckpt_path: str,
    epoch: int,
    cfg: PatchAxialARCFG,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    best_val_roll_corr_24: float,
    extra: Optional[Dict[str, Any]] = None,
    ema: Optional[EMAHelper] = None,
):
    model_raw = unwrap_model(model)
    current_sd = model_raw.state_dict()
    ema_backup = getattr(ema, "backup", {}) if (ema is not None and getattr(ema, "_applied", False)) else {}
    model_state_cpu = {
        k: (ema_backup[k] if k in ema_backup else v).detach().cpu().clone()
        for k, v in current_sd.items()
    }
    payload = {
        "epoch": int(epoch),
        "cfg": asdict(cfg),
        "model": model_state_cpu,
        "model_ema": None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_val_roll_corr_24": float(best_val_roll_corr_24),
        "extra": {} if extra is None else extra,
    }
    if ema is not None:
        # Do not call ema.apply_shadow() here. Checkpointing can happen inside
        # an EMA-evaluation context; mutating/restoring here would overwrite the
        # outer backup and continue training from EMA weights.
        payload["model_ema"] = ema.shadow_state_dict_cpu()
    torch.save(payload, ckpt_path)

__all__ = [name for name in globals() if not name.startswith('__')]
