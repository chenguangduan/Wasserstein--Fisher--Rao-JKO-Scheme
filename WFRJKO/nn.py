from typing import Any, Dict, Sequence

import torch
from torch import nn


ArchConfig = Dict[str, Any]


class DenseODENet(nn.Module):
    """Fully connected GELU network f(t, x), simplified from FFJORD's ODEnet.

    The time t is concatenated to the input of *every* linear layer, so the
    time dependence is not washed out in deeper layers. The output layer is
    initialized at zero, i.e. the initial velocity / reaction is exactly zero,
    which is the identity map of a JKO step.
    """

    def __init__(
        self,
        input_dim: int,
        out_dim: int,
        hidden_dims: Sequence[int] = (128, 128, 128),
    ) -> None:
        super().__init__()
        dims = [input_dim, *hidden_dims, out_dim]
        self.layers = nn.ModuleList(
            nn.Linear(d_in + 1, d_out) for d_in, d_out in zip(dims[:-1], dims[1:]))
        self.activation = nn.GELU()
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(
        self,
        t: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        # time column with the dtype/device of x (works for scalar or per-sample t)
        tt = torch.ones_like(x[:, :1]) * t.to(x.dtype).reshape(-1, 1)
        for layer in self.layers[:-1]:
            x = self.activation(layer(torch.cat((x, tt), 1)))
        return self.layers[-1](torch.cat((x, tt), 1))


def build_net(
    input_dim: int,
    out_dim: int,
    arch: ArchConfig,
) -> nn.Module:
    """Build a velocity / reaction network from a config dict,
    e.g. dict(hidden_dims=[128, 128, 128])."""
    return DenseODENet(input_dim=input_dim, out_dim=out_dim, **arch)
