"""Função de distância de emparelhamento de gradientes (Eq. 10 de Zhao et al., ICLR 2021)."""

from __future__ import annotations

from typing import Sequence
import torch


def _distance_wb(gwr: torch.Tensor, gws: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Distância do cosseno agrupada por neurônio/canal de saída (output-node-wise)."""
    shape = gwr.shape
    if len(shape) == 4:      # Conv: (out, in, h, w) -> (out, in*h*w)
        gwr = gwr.reshape(shape[0], -1)
        gws = gws.reshape(shape[0], -1)
    elif len(shape) == 3:    # Layernorm/outros 3D
        gwr = gwr.reshape(shape[0], -1)
        gws = gws.reshape(shape[0], -1)
    elif len(shape) == 2:    # Linear: (out, in)
        pass
    elif len(shape) == 1:    # Bias / affine norm: (out,) -> (1, out)
        gwr = gwr.reshape(1, -1)
        gws = gws.reshape(1, -1)
        return torch.tensor(0.0, device=gwr.device)  # Conforme implementação oficial VICO-UoE (ignora 1D bias/norm)

    dot = torch.sum(gwr * gws, dim=-1)
    norm_r = torch.norm(gwr, dim=-1)
    norm_s = torch.norm(gws, dim=-1)
    cos_sim = dot / (norm_r * norm_s + eps)
    return torch.sum(1.0 - cos_sim)


def gradient_matching_loss(
    gw_real: Sequence[torch.Tensor],
    gw_syn: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Soma camada-a-camada das distâncias de gradiente (Eq. 10 de Zhao et al., 2021)."""
    total = torch.tensor(0.0, device=gw_syn[0].device)
    for gwr, gws in zip(gw_real, gw_syn):
        total = total + _distance_wb(gwr, gws)
    return total
