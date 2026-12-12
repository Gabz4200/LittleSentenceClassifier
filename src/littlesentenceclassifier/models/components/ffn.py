import torch
import torch.nn.functional as F
from torch import nn


class SwiGLU(nn.Module):
    def __init__(self, input_dim: int, intermediate_dim: int, output_dim: int) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.intermediate_dim = intermediate_dim
        self.output_dim = output_dim

        self.in_proj: nn.Linear = nn.Linear(
            in_features=input_dim, out_features=intermediate_dim, bias=False
        )

        self.gate_proj: nn.Linear = nn.Linear(
            in_features=input_dim, out_features=intermediate_dim, bias=False
        )

        self.out_proj: nn.Linear = nn.Linear(
            in_features=intermediate_dim, out_features=output_dim, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate: torch.Tensor = F.silu(self.gate_proj(x))
        x_in: torch.Tensor = self.in_proj(x)
        out = self.out_proj(x_in * gate)
        return out


class MLP(nn.Module):
    def __init__(self, input_dim: int, intermediate_dim: int, output_dim: int) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.intermediate_dim = intermediate_dim
        self.output_dim = output_dim

        self.in_proj: nn.Linear = nn.Linear(
            in_features=input_dim, out_features=intermediate_dim
        )
        self.out_proj: nn.Linear = nn.Linear(
            in_features=intermediate_dim, out_features=output_dim
        )
        self.activation: nn.SiLU = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_x = self.in_proj(x)
        in_x = self.activation(in_x)
        out_x = self.out_proj(in_x)
        return out_x
