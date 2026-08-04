# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.forecasting.utils import *

# =========================
# EMA helper
# =========================

class EMAHelper:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        m = unwrap_model(model)
        self.shadow = {name: p.detach().clone() for name, p in m.named_parameters()}
        self.backup: Dict[str, torch.Tensor] = {}
        self._applied = False

    @torch.no_grad()
    def update(self, model: nn.Module):
        if self._applied:
            raise RuntimeError("EMAHelper.update() was called while EMA shadow weights are applied.")
        m = unwrap_model(model)
        for name, p in m.named_parameters():
            if name not in self.shadow:
                self.shadow[name] = p.detach().clone()
            else:
                self.shadow[name].mul_(self.decay).add_(p.detach(), alpha=(1.0 - self.decay))

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module):
        # Idempotent: avoids losing the real training weights when save_checkpoint()
        # is called inside an EMA-eval block.
        if self._applied:
            return
        m = unwrap_model(model)
        self.backup = {}
        for name, p in m.named_parameters():
            self.backup[name] = p.detach().clone()
            p.data.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
        self._applied = True

    @torch.no_grad()
    def restore(self, model: nn.Module):
        if not self._applied:
            return
        m = unwrap_model(model)
        for name, p in m.named_parameters():
            if name in self.backup:
                p.data.copy_(self.backup[name])
        self.backup = {}
        self._applied = False

    def shadow_state_dict_cpu(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

__all__ = [name for name in globals() if not name.startswith('__')]
