# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *

# =========================
# Continuous patch AR model
# =========================

class LayerNormFP32(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        return super().forward(x.float()).to(dtype)


@dataclass
class PatchAxialARCFG:
    n_neurons: int
    n_sessions: int = 1
    patch_len: int = 4
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 3
    d_ff: int = 2048
    dropout: float = 0.10
    emb_dropout: float = 0.10
    attn_dropout: float = 0.10
    rope_theta: float = 10000.0
    use_abs_time_emb: bool = False
    max_time_emb_len: int = 512
    neuron_topk: int = -1
    out_dim: int = 1


class TemporalMHA_RoPE(nn.Module):
    def __init__(self, d_model: int, n_heads: int, attn_dropout: float = 0.0, rope_theta: float = 10000.0, causal: bool = True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.h = n_heads
        self.dh = d_model // n_heads
        if self.dh % 2 != 0:
            raise ValueError("RoPE head dimension must be even")
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = float(attn_dropout)
        self.causal = causal
        inv = 1.0 / (rope_theta ** (torch.arange(0, self.dh, 2).float() / self.dh))
        self.register_buffer("inv_freq", inv, persistent=False)

    def _apply_rope(self, q: torch.Tensor, k: torch.Tensor, time_pos_bt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.einsum("bt,d->btd", time_pos_bt.float(), self.inv_freq)
        cos = torch.cos(freqs).unsqueeze(1).repeat_interleave(2, dim=-1).to(dtype=q.dtype)
        sin = torch.sin(freqs).unsqueeze(1).repeat_interleave(2, dim=-1).to(dtype=q.dtype)
        def rotate_half(x: torch.Tensor) -> torch.Tensor:
            x_even = x[..., ::2]
            x_odd = x[..., 1::2]
            return torch.stack([-x_odd, x_even], dim=-1).flatten(-2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        return q, k

    def _manual_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        t = q.size(-2)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        if self.causal:
            causal_mask = torch.triu(torch.ones(t, t, device=q.device, dtype=torch.bool), diagonal=1)
            att = att.masked_fill(causal_mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = F.dropout(att, p=self.attn_dropout, training=self.training)
        return torch.matmul(att, v)

    def forward(self, x_btd: torch.Tensor, time_pos_bt: torch.Tensor) -> torch.Tensor:
        b, t, d = x_btd.shape
        qkv = self.qkv(x_btd).reshape(b, t, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self._apply_rope(q, k, time_pos_bt)
        dropout_p = self.attn_dropout if self.training else 0.0
        try:
            y = F.scaled_dot_product_attention(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                attn_mask=None,
                dropout_p=dropout_p,
                is_causal=bool(self.causal),
            )
        except Exception:
            # Fallback for older PyTorch builds or unsupported SDPA kernels.
            y = self._manual_attention(q, k, v)
        y = y.transpose(1, 2).contiguous().reshape(b, t, d)
        return self.proj(y)


class NeuronMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, attn_dropout: float = 0.0, k_keep: int = -1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.h = n_heads
        self.dh = d_model // n_heads
        self.k_keep = k_keep
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = float(attn_dropout)

    def _manual_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n: int) -> torch.Tensor:
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        if self.k_keep is not None and self.k_keep > 0 and self.k_keep < n:
            topv, topi = torch.topk(att, self.k_keep, dim=-1)
            sparse_att = torch.full_like(att, float("-inf"))
            att = sparse_att.scatter(-1, topi, topv)
        att = F.softmax(att, dim=-1)
        att = F.dropout(att, p=self.attn_dropout, training=self.training)
        return torch.matmul(att, v)

    def forward(self, x_bnd: torch.Tensor) -> torch.Tensor:
        b, n, d = x_bnd.shape
        qkv = self.qkv(x_bnd).reshape(b, n, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        use_sparse_topk = self.k_keep is not None and self.k_keep > 0 and self.k_keep < n
        dropout_p = self.attn_dropout if self.training else 0.0
        if use_sparse_topk:
            # SDPA does not support the per-query dynamic top-k sparsity used here.
            y = self._manual_attention(q, k, v, n)
        else:
            try:
                y = F.scaled_dot_product_attention(
                    q.contiguous(),
                    k.contiguous(),
                    v.contiguous(),
                    attn_mask=None,
                    dropout_p=dropout_p,
                    is_causal=False,
                )
            except Exception:
                y = self._manual_attention(q, k, v, n)
        y = y.transpose(1, 2).contiguous().reshape(b, n, d)
        return self.proj(y)


class AxialARBlock(nn.Module):
    def __init__(self, cfg: PatchAxialARCFG):
        super().__init__()
        d = cfg.d_model
        self.t_ln = LayerNormFP32(d)
        self.t_attn = TemporalMHA_RoPE(d_model=d, n_heads=cfg.n_heads, attn_dropout=cfg.attn_dropout, rope_theta=cfg.rope_theta, causal=True)
        self.n_ln = LayerNormFP32(d)
        self.n_attn = NeuronMHA(d_model=d, n_heads=cfg.n_heads, attn_dropout=cfg.attn_dropout, k_keep=cfg.neuron_topk if cfg.neuron_topk > 0 else -1)
        self.ff_ln = LayerNormFP32(d)
        self.ff = nn.Sequential(nn.Linear(d, cfg.d_ff, bias=False), nn.GELU(), nn.Linear(cfg.d_ff, d, bias=False))
        self.drop = nn.Dropout(cfg.dropout)
        # Important for torch.compile + DDP.  Keeping this as a Python float can
        # become a SymFloat in Dynamo's DDP graph splitter, and AOTAutograd may
        # crash with: AttributeError: 'float' object has no attribute 'meta'.
        # Registering it as a 0-d tensor buffer keeps it inside the tensor graph.
        self.register_buffer(
            "res_scale",
            torch.tensor(1.0 / math.sqrt(3 * cfg.n_layers), dtype=torch.float32),
            persistent=False,
        )

    def forward(self, x_bntd: torch.Tensor, time_pos_bt: torch.Tensor) -> torch.Tensor:
        b, n, t, d = x_bntd.shape
        scale = self.res_scale.to(device=x_bntd.device, dtype=x_bntd.dtype)
        x = x_bntd.reshape(b * n, t, d)
        tp = time_pos_bt.unsqueeze(1).expand(b, n, t).reshape(b * n, t)
        x = x + scale * self.drop(self.t_attn(self.t_ln(x), tp))
        x = x.reshape(b, n, t, d)
        x2 = x.permute(0, 2, 1, 3).contiguous().reshape(b * t, n, d)
        x2 = x2 + scale * self.drop(self.n_attn(self.n_ln(x2)))
        x = x2.reshape(b, t, n, d).permute(0, 2, 1, 3).contiguous()
        x = x + scale * self.drop(self.ff(self.ff_ln(x)))
        return x


def patchify_history(values_bnt: torch.Tensor, patch_len: int) -> torch.Tensor:
    b, n, t = values_bnt.shape
    if t % patch_len != 0:
        raise ValueError(f"History length {t} must be divisible by patch_len={patch_len}")
    return values_bnt.reshape(b, n, t // patch_len, patch_len)


def align_history_len(requested_len: int, total_len: int, patch_len: int) -> int:
    max_valid = ((total_len - 1) // patch_len) * patch_len
    if max_valid < patch_len:
        return 0
    out = min(int(requested_len), int(max_valid))
    out = (out // patch_len) * patch_len
    return max(out, patch_len)


class PatchContinuousAxialAR(nn.Module):
    def __init__(self, cfg: PatchAxialARCFG):
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.patch_len, cfg.d_model, bias=False)
        self.neuron_emb = nn.Embedding(cfg.n_neurons, cfg.d_model)
        self.session_emb = nn.Embedding(cfg.n_sessions, cfg.d_model)
        self.time_emb = nn.Embedding(cfg.max_time_emb_len, cfg.d_model) if cfg.use_abs_time_emb else None
        self.drop = nn.Dropout(cfg.emb_dropout)
        self.blocks = nn.ModuleList([AxialARBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = LayerNormFP32(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.out_dim * cfg.patch_len, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def encode(
        self,
        patch_values_bnpl: torch.Tensor,
        neuron_ids_bnp: torch.Tensor,
        patch_pos_bp: torch.Tensor,
        session_id_b: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.in_proj(patch_values_bnpl) + self.neuron_emb(neuron_ids_bnp)
        if session_id_b is not None:
            x = x + self.session_emb(session_id_b.long())[:, None, None, :]
        if self.time_emb is not None:
            max_pos = int(patch_pos_bp.max().item()) if patch_pos_bp.numel() > 0 else 0
            if max_pos >= self.cfg.max_time_emb_len:
                raise ValueError(f"patch position {max_pos} exceeds max_time_emb_len={self.cfg.max_time_emb_len}")
            x = x + self.time_emb(patch_pos_bp).unsqueeze(1)
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x, patch_pos_bp)
        return self.ln_f(x)

    def predict_params(
        self,
        history_bnt: torch.Tensor,
        neuron_ids_bn: torch.Tensor,
        session_id_b: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, n, _ = history_bnt.shape
        if neuron_ids_bn.ndim == 1:
            if int(neuron_ids_bn.numel()) != n:
                raise ValueError(f"neuron_ids_bn must match n={n}, got {tuple(neuron_ids_bn.shape)}")
            neuron_ids_bn = neuron_ids_bn.view(1, n).expand(b, n)
        if neuron_ids_bn.shape != (b, n):
            raise ValueError(f"neuron_ids_bn must be [B,N]={b,n}, got {tuple(neuron_ids_bn.shape)}")
        patch_values = patchify_history(history_bnt, self.cfg.patch_len)
        _, _, p, _ = patch_values.shape
        patch_pos_bp = torch.arange(p, device=history_bnt.device).unsqueeze(0).expand(b, p)
        neuron_ids_bnp = neuron_ids_bn.long().unsqueeze(-1).expand(b, n, p)
        x = self.encode(patch_values, neuron_ids_bnp, patch_pos_bp, session_id_b=session_id_b)
        out = self.head(x).reshape(b, n, p, self.cfg.out_dim, self.cfg.patch_len)
        if self.cfg.out_dim == 1:
            return out[..., 0, :], None
        return out[..., 0, :], out[..., 1, :]

    def predict_next_patch(
        self,
        history_bnt: torch.Tensor,
        neuron_ids_bn: torch.Tensor,
        session_id_b: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        pred_mean_full, pred_logvar_full = self.predict_params(history_bnt, neuron_ids_bn, session_id_b=session_id_b)
        pred_mean_next = pred_mean_full[:, :, -1, :]
        pred_logvar_next = None if pred_logvar_full is None else pred_logvar_full[:, :, -1, :]
        return pred_mean_next, pred_logvar_next

    def forward(
        self,
        history_bnt: torch.Tensor,
        neuron_ids_bn: torch.Tensor,
        session_id_b: Optional[torch.Tensor] = None,
        return_full: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """DDP/torch.compile friendly entry point.

        Do not call custom methods through DDP directly. DDP only wraps
        forward(), so training should use this method via model_run(...).
        return_full=True returns predictions for all history patches;
        return_full=False returns only the next patch prediction.
        """
        if return_full:
            return self.predict_params(history_bnt, neuron_ids_bn, session_id_b=session_id_b)
        return self.predict_next_patch(history_bnt, neuron_ids_bn, session_id_b=session_id_b)

# Shared embedding expansion helpers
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

__all__ = [name for name in globals() if not name.startswith('__')]
