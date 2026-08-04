# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.decoding.utils import *
from capt_hydra.models.continuous_backbone import *

def _expand_embedding_(emb: nn.Embedding, new_rows: int, init: str = "normal") -> nn.Embedding:
    if int(new_rows) <= 0:
        return emb
    old_w = emb.weight.data
    old_n, d = old_w.shape
    new_w = old_w.new_empty((old_n + int(new_rows), d))
    new_w[:old_n] = old_w
    if init == "zeros":
        new_w[old_n:] = 0.0
    elif init == "mean":
        mu = old_w.mean(dim=0, keepdim=True)
        new_w[old_n:] = mu + 0.01 * torch.randn_like(new_w[old_n:])
    else:
        new_w[old_n:] = 0.02 * torch.randn_like(new_w[old_n:])
    emb.weight = nn.Parameter(new_w, requires_grad=emb.weight.requires_grad)
    emb.num_embeddings = old_n + int(new_rows)
    return emb


def expand_backbone_embeddings(model: PatchContinuousAxialAR, n_sessions: int, n_neurons: int) -> PatchContinuousAxialAR:
    device = model.neuron_emb.weight.device
    add_s = max(0, int(n_sessions) - model.session_emb.num_embeddings)
    add_n = max(0, int(n_neurons) - model.neuron_emb.num_embeddings)
    if add_s > 0:
        _expand_embedding_(model.session_emb, add_s, init="mean")
    if add_n > 0:
        _expand_embedding_(model.neuron_emb, add_n, init="normal")
    model.cfg.n_sessions = model.session_emb.num_embeddings
    model.cfg.n_neurons = model.neuron_emb.num_embeddings
    model.to(device)
    return model


def load_backbone_from_ckpt(
    ckpt_path: str,
    device: str,
    target_n_neurons: int,
    target_n_sessions: int,
    prefer_ema: bool = True,
    allow_expand: bool = False,
) -> PatchContinuousAxialAR:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        state_raw = ckpt["model"]
        state_ema = ckpt.get("model_ema", None)
        cfg_dict = dict(ckpt.get("cfg", {}))
    else:
        state_raw = ckpt
        state_ema = None
        cfg_dict = {}
    state = state_ema if (prefer_ema and isinstance(state_ema, dict)) else state_raw
    state = strip_module_prefix(state)

    # Infer missing config fields from state dict if needed.
    if "in_proj.weight" in state:
        cfg_dict.setdefault("patch_len", int(state["in_proj.weight"].shape[1]))
        cfg_dict.setdefault("d_model", int(state["in_proj.weight"].shape[0]))
    if "neuron_emb.weight" in state:
        cfg_dict.setdefault("n_neurons", int(state["neuron_emb.weight"].shape[0]))
    if "session_emb.weight" in state:
        cfg_dict.setdefault("n_sessions", int(state["session_emb.weight"].shape[0]))
    n_layers = 0
    for k in state.keys():
        m = re.match(r"blocks\.(\d+)\.", str(k))
        if m:
            n_layers = max(n_layers, int(m.group(1)) + 1)
    cfg_dict.setdefault("n_layers", n_layers if n_layers > 0 else 3)
    cfg_dict.setdefault("n_neurons", int(target_n_neurons))
    cfg_dict.setdefault("n_sessions", int(target_n_sessions))

    cfg = PatchAxialARCFG(**{k: v for k, v in cfg_dict.items() if k in PatchAxialARCFG.__annotations__})
    model = PatchContinuousAxialAR(cfg)

    # Load checkpoint weights BEFORE optional expansion. strict=False does not
    # ignore shape mismatches, so expanding embeddings first would make
    # neuron_emb/session_emb incompatible with the checkpoint tensors.
    missing, unexpected = model.load_state_dict(state, strict=False)

    if cfg.n_neurons < target_n_neurons or cfg.n_sessions < target_n_sessions:
        if allow_expand:
            ddp_print(
                f"[Backbone] expanding embeddings after load: "
                f"neurons {cfg.n_neurons}->{target_n_neurons}, "
                f"sessions {cfg.n_sessions}->{target_n_sessions}. "
                f"New rows are randomly/mean initialized."
            )
            model = expand_backbone_embeddings(model, target_n_sessions, target_n_neurons)
        else:
            raise ValueError(
                f"Backbone embeddings are smaller than registry: "
                f"ckpt neurons/sessions={cfg.n_neurons}/{cfg.n_sessions}, "
                f"target={target_n_neurons}/{target_n_sessions}. "
                f"Use --allow_expand_backbone_embeddings 1 only if you really want random new embeddings."
            )
    if missing:
        ddp_print("[Backbone] missing keys (first 20):", missing[:20])
    if unexpected:
        ddp_print("[Backbone] unexpected keys (first 20):", unexpected[:20])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ddp_print(
        f"[Backbone] loaded frozen ckpt={ckpt_path} prefer_ema={prefer_ema} "
        f"n_sessions={model.cfg.n_sessions} n_neurons={model.cfg.n_neurons} "
        f"patch_len={model.cfg.patch_len} d_model={model.cfg.d_model}"
    )
    return model

__all__ = [name for name in globals() if not name.startswith('__')]
