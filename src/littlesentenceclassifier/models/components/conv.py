import torch
import torch.nn.functional as F
from torch import nn


class LivConv(nn.Module):
    def __init__(self, features_dim: int, kernel_size: int = 5) -> None:
        """Inspired by https://arxiv.org/pdf/2511.23404"""
        self.feature_dim = features_dim
        self.kernel_size = kernel_size

        self.in_proj: nn.Linear = nn.Linear(
            in_features=features_dim, out_features=features_dim
        )
        self.in_gate_proj: nn.Linear = nn.Linear(
            in_features=features_dim, out_features=features_dim
        )
        self.out_gate_proj: nn.Linear = nn.Linear(
            in_features=features_dim, out_features=features_dim
        )

        # This is supposed to be a Depthwise Causal 1D Convolution with no downsampling
        self.inner_conv: nn.Conv1d = nn.Conv1d(
            in_channels=features_dim,
            kernel_size=self.kernel_size,
            out_channels=features_dim,
            padding=self.kernel_size - 1,  # will this left pad?
            padding_mode="zeros",
            stride=1,
            groups=features_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.in_proj(x) * self.in_gate_proj(x)
        x_out = self.inner_conv(x_in) * self.out_gate_proj(x)
        return x_out
