r"""
SwiGLU channel-mixing feed-forward network.
"""

import torch
import torch.nn.functional as F
from torch import nn


class SwiGLUFeedForward(nn.Module):
    r"""
    SwiGLUFeedForward(d_model, expansion_factor=2.67)

    SwiGLU channel-mixing feed-forward network.

    Computes :math:`\text{down}(\text{silu}(\text{gate}(x)) \odot \text{up}(x))`
    where :math:`\odot` is element-wise multiplication.

    Args:
        d_model (int): Input and output feature dimension.
        expansion_factor (float, optional): Expansion factor applied to
            ``d_model`` to derive the hidden width. The hidden width is rounded
            up to a multiple of 64 for tensor-core efficiency.
            Default: ``2.67``.

    Returns:
        Tensor: Output tensor of the same shape as the input,
        :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.

    Examples::
        >>> import torch
        >>> ffn = SwiGLUFeedForward(d_model=16, expansion_factor=2.0)
        >>> x = torch.randn(2, 5, 16)
        >>> ffn(x).shape
        torch.Size([2, 5, 16])
    """

    def __init__(self, d_model: int, expansion_factor: float = 2.67) -> None:
        super().__init__()
        # Align hidden width to a multiple of 64 for tensor-core efficiency
        raw_hidden_dim = int(d_model * expansion_factor)
        hidden_dim = ((raw_hidden_dim + 63) // 64) * 64

        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        r"""
        forward(hidden_states) -> Tensor

        Apply the SwiGLU feed-forward transformation.

        Args:
            hidden_states (Tensor): Input tensor of shape
                :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.

        Returns:
            Tensor: Output tensor of the same shape as ``hidden_states``.
        """
        # hidden_states: (batch_size, seq_len, d_model)
        gated_hidden = F.silu(self.gate_proj(hidden_states)) * self.up_proj(
            hidden_states
        )
        return self.down_proj(gated_hidden)
