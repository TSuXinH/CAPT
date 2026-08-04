# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.decoding.utils import *
from capt_hydra.models.continuous_backbone import *
from capt_hydra.data.behavior import *

# ============================================================
# Backbone feature extraction and nonlinear decoding head
# ============================================================

@torch.no_grad()
def backbone_encode_continuous_patches(
    backbone: PatchContinuousAxialAR,
    xBNT: torch.Tensor,
    lengths: torch.Tensor,
    session_idB: torch.Tensor,
    neuron_offset: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xBNT = xBNT.to(device, non_blocking=True).float()
    lengths = lengths.to(device, non_blocking=True).long()
    session_idB = session_idB.to(device, non_blocking=True).long()
    B, N, Tm = xBNT.shape
    L = int(backbone.cfg.patch_len)
    p_lengths = (lengths // L).long()
    p_max = int(p_lengths.max().item()) if B > 0 else 0
    if p_max <= 0:
        raise ValueError("No valid patches in batch")
    h_out = torch.zeros((B, N, p_max, int(backbone.cfg.d_model)), device=device, dtype=xBNT.dtype)
    neuron_idsBN = (torch.arange(N, device=device, dtype=torch.long).unsqueeze(0).expand(B, N) + int(neuron_offset))
    for b in range(B):
        Pi = int(p_lengths[b].item())
        if Pi <= 0:
            continue
        Ti = Pi * L
        x_i = xBNT[b:b + 1, :, :Ti]
        patches = patchify_history(x_i, L)
        patch_pos = torch.arange(Pi, device=device, dtype=torch.long).unsqueeze(0)
        neuron_ids_bnp = neuron_idsBN[b:b + 1].unsqueeze(-1).expand(1, N, Pi)
        sid = session_idB[b:b + 1]
        h_i = backbone.encode(patches, neuron_ids_bnp, patch_pos, session_id_b=sid)
        h_out[b, :, :Pi] = h_i[0]
    return h_out, p_lengths, neuron_idsBN


class DecodeHeadLowRankUVContinuous(nn.Module):
    """Nonlinear gated low-rank head for global-neuron multi-session decoding.

    hBNTD:      [B, N, P, D]
    neuron_ids: [B, N] global ids from registry offsets
    output:     [B, C, P * up]
    """
    def __init__(
        self,
        d_model: int,
        n_neurons_total: int,
        beh_channels: int = 3,
        up: int = 4,
        rank: int = 16,
        conv_kernel: int = 9,
        conv_init_identity: int = 1,
        conv_bias: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.C = int(beh_channels)
        self.up = int(up)
        self.O = int(self.C * self.up)
        self.Ntot = int(n_neurons_total)
        D = int(d_model)
        R = int(rank)
        self.rank = R
        self.A_u = nn.Parameter(torch.randn(self.O, R, D) * 0.02)
        self.A_v = nn.Parameter(torch.randn(self.O, R, D) * 0.02)
        self.B = nn.Parameter(torch.randn(self.O, self.Ntot, R) * 0.02)
        self.b = nn.Parameter(torch.zeros(self.O))
        self.drop = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()
        k = int(conv_kernel)
        if k is not None and k > 1:
            if k % 2 == 0:
                raise ValueError("conv_kernel must be odd when smoothing is enabled")
            self.smooth = nn.Conv1d(self.C, self.C, kernel_size=k, padding=k // 2,
                                    groups=self.C, bias=bool(conv_bias))
            if int(conv_init_identity):
                with torch.no_grad():
                    self.smooth.weight.zero_()
                    self.smooth.weight[:, 0, k // 2] = 1.0
                    if self.smooth.bias is not None:
                        self.smooth.bias.zero_()
        else:
            self.smooth = None

    def forward(self, hBNTD: torch.Tensor, neuron_idsBN: torch.Tensor) -> torch.Tensor:
        B, N, T, _ = hBNTD.shape
        nid = neuron_idsBN.long()
        if int(nid.min().item()) < 0 or int(nid.max().item()) >= self.Ntot:
            raise ValueError(f"neuron_ids out of range: min={int(nid.min())} max={int(nid.max())} Ntot={self.Ntot}")
        u = torch.einsum("bntd,ord->bntor", hBNTD, self.A_u)
        v = torch.einsum("bntd,ord->bntor", hBNTD, self.A_v)
        z = self.drop(u * F.gelu(v))
        Bsel = self.B[:, nid, :].permute(1, 0, 2, 3).contiguous()  # [B,O,N,R]
        y = torch.einsum("bntor,bonr->bto", z, Bsel) + self.b[None, None, :]
        y = y.view(B, T, self.C, self.up).permute(0, 2, 1, 3).contiguous().view(B, self.C, T * self.up)
        if self.smooth is not None:
            y = self.smooth(y)
        return y


class DecodeHeadNeuronMLPContinuous(nn.Module):
    """Shared-MLP neuron-conditioned decoding head.

    This is the parameter-efficient alternative to DecodeHeadLowRankUVContinuous.
    It removes the free per-neuron B table [O, N_total, R]. Instead, a shared
    MLP maps the frozen backbone neuron embedding e_n to the neuron-specific
    decoding weight B_n [O, R]. The head still uses neuron identity, but the
    trainable decoding rule is shared across neurons.

    hBNTD:      [B, N, P, D]
    neuron_ids: [B, N] global ids from registry offsets
    output:     [B, C, P * up]
    """
    def __init__(
        self,
        d_model: int,
        n_neurons_total: int,
        neuron_embed_weight: torch.Tensor,
        beh_channels: int = 3,
        up: int = 4,
        rank: int = 16,
        mlp_hidden: int = 256,
        mlp_layers: int = 2,
        mlp_dropout: float = 0.0,
        train_neuron_embedding: int = 0,
        conv_kernel: int = 9,
        conv_init_identity: int = 1,
        conv_bias: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.head_type = "neuron_mlp"
        self.C = int(beh_channels)
        self.up = int(up)
        self.O = int(self.C * self.up)
        self.Ntot = int(n_neurons_total)
        D = int(d_model)
        R = int(rank)
        self.rank = R
        self.has_free_neuron_rows = False

        if neuron_embed_weight.ndim != 2:
            raise ValueError(f"neuron_embed_weight must be [N,D], got {tuple(neuron_embed_weight.shape)}")
        if int(neuron_embed_weight.shape[0]) < self.Ntot:
            raise ValueError(
                f"neuron_embed_weight has only {neuron_embed_weight.shape[0]} rows but Ntot={self.Ntot}"
            )
        self.neuron_embed_dim = int(neuron_embed_weight.shape[1])
        init_weight = neuron_embed_weight[:self.Ntot].detach().float().clone()
        if int(train_neuron_embedding):
            self.neuron_embed = nn.Embedding(self.Ntot, self.neuron_embed_dim)
            with torch.no_grad():
                self.neuron_embed.weight.copy_(init_weight)
        else:
            self.neuron_embed = None
            # Not persistent to keep head checkpoints small. It is rebuilt from
            # the backbone each run, so the saved head remains tied to the
            # corresponding backbone checkpoint.
            self.register_buffer("neuron_embed_weight", init_weight, persistent=False)

        self.A_u = nn.Parameter(torch.randn(self.O, R, D) * 0.02)
        self.A_v = nn.Parameter(torch.randn(self.O, R, D) * 0.02)
        self.b = nn.Parameter(torch.zeros(self.O))
        self.drop = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()

        hidden = int(mlp_hidden)
        layers = max(1, int(mlp_layers))
        mlp_modules: List[nn.Module] = [LayerNormFP32(self.neuron_embed_dim)]
        in_dim = self.neuron_embed_dim
        for _ in range(max(0, layers - 1)):
            mlp_modules.append(nn.Linear(in_dim, hidden))
            mlp_modules.append(nn.GELU())
            if float(mlp_dropout) > 0:
                mlp_modules.append(nn.Dropout(float(mlp_dropout)))
            in_dim = hidden
        mlp_modules.append(nn.Linear(in_dim, self.O * R))
        self.B_mlp = nn.Sequential(*mlp_modules)
        self._init_b_mlp()

        k = int(conv_kernel)
        if k is not None and k > 1:
            if k % 2 == 0:
                raise ValueError("conv_kernel must be odd when smoothing is enabled")
            self.smooth = nn.Conv1d(self.C, self.C, kernel_size=k, padding=k // 2,
                                    groups=self.C, bias=bool(conv_bias))
            if int(conv_init_identity):
                with torch.no_grad():
                    self.smooth.weight.zero_()
                    self.smooth.weight[:, 0, k // 2] = 1.0
                    if self.smooth.bias is not None:
                        self.smooth.bias.zero_()
        else:
            self.smooth = None

    def _init_b_mlp(self) -> None:
        linears = [m for m in self.B_mlp.modules() if isinstance(m, nn.Linear)]
        for lin in linears[:-1]:
            nn.init.xavier_uniform_(lin.weight)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)
        if linears:
            nn.init.normal_(linears[-1].weight, mean=0.0, std=0.02)
            if linears[-1].bias is not None:
                nn.init.zeros_(linears[-1].bias)

    def _lookup_neuron_embeddings(self, nid: torch.Tensor) -> torch.Tensor:
        if int(nid.min().item()) < 0 or int(nid.max().item()) >= self.Ntot:
            raise ValueError(f"neuron_ids out of range: min={int(nid.min())} max={int(nid.max())} Ntot={self.Ntot}")
        if self.neuron_embed is not None:
            return self.neuron_embed(nid)
        return F.embedding(nid, self.neuron_embed_weight.to(device=nid.device))

    def forward(self, hBNTD: torch.Tensor, neuron_idsBN: torch.Tensor) -> torch.Tensor:
        B, N, T, _ = hBNTD.shape
        nid = neuron_idsBN.long()
        u = torch.einsum("bntd,ord->bntor", hBNTD, self.A_u)
        v = torch.einsum("bntd,ord->bntor", hBNTD, self.A_v)
        z = self.drop(u * F.gelu(v))
        e = self._lookup_neuron_embeddings(nid).to(dtype=hBNTD.dtype)  # [B,N,E]
        Bsel = self.B_mlp(e).view(B, N, self.O, self.rank).contiguous()  # [B,N,O,R]
        y = torch.einsum("bntor,bnor->bto", z, Bsel) + self.b[None, None, :]
        y = y.view(B, T, self.C, self.up).permute(0, 2, 1, 3).contiguous().view(B, self.C, T * self.up)
        if self.smooth is not None:
            y = self.smooth(y)
        return y


def build_decode_head(args: argparse.Namespace, backbone: PatchContinuousAxialAR, meta: Dict[str, Any]) -> nn.Module:
    head_type = str(getattr(args, "head_type", "per_neuron_b")).lower().strip()
    common = dict(
        d_model=int(backbone.cfg.d_model),
        n_neurons_total=int(meta["n_neurons_total"]),
        beh_channels=int(args.beh_channels),
        up=int(backbone.cfg.patch_len),
        rank=int(args.decode_rank),
        conv_kernel=int(args.decode_conv_kernel),
        conv_init_identity=int(args.decode_conv_init_identity),
        conv_bias=int(args.decode_conv_bias),
        dropout=float(args.decode_dropout),
    )
    if head_type in ("per_neuron_b", "per_neuron", "table", "global_b"):
        head = DecodeHeadLowRankUVContinuous(**common)
        head.head_type = "per_neuron_b"
        head.has_free_neuron_rows = True
        return head
    if head_type in ("neuron_mlp", "mlp", "embedding_mlp", "shared_mlp"):
        return DecodeHeadNeuronMLPContinuous(
            **common,
            neuron_embed_weight=backbone.neuron_emb.weight.detach().cpu(),
            mlp_hidden=int(args.mlp_hidden),
            mlp_layers=int(args.mlp_layers),
            mlp_dropout=float(args.mlp_dropout),
            train_neuron_embedding=int(args.mlp_train_neuron_embedding),
        )
    raise ValueError(f"Unsupported --head_type={args.head_type}. Use per_neuron_b or neuron_mlp.")

__all__ = [name for name in globals() if not name.startswith('__')]
