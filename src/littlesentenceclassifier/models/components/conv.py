r"""
Linear Input-Varying Convolution (LIVConv) local sequence mixer.
"""

import torch
from torch import nn


class LIVConvMixer(nn.Module):
    r"""
    LIVConvMixer(d_model, kernel_size=5, causal=False)

    Linear Input-Varying Convolution (LIVConv) local sequence mixer.

    Projects token states into ``(input_gate, output_gate, value)``, modulates
    the value before and after a depthwise 1D convolution, and projects back
    to ``d_model``.

    Args:
        d_model (int): Input and output feature dimension.
        kernel_size (int, optional): Width of the depthwise 1D convolution.
            Non-causal mixing requires an odd kernel size. Default: ``5``.
        causal (bool, optional): If ``True``, pad left and trim to keep the
            convolution causal. Default: ``False``.

    Raises:
        ValueError: If ``causal`` is ``False`` and ``kernel_size`` is even.

    Returns:
        Tensor: Output tensor of the same shape as the input,
        :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.

    .. note::
        Padding tokens are zeroed before the depthwise convolution so padding
        never bleeds into neighboring real tokens.

    Examples::
        >>> import torch
        >>> mixer = LIVConvMixer(d_model=16, kernel_size=3)
        >>> x = torch.randn(2, 7, 16)
        >>> mixer(x).shape
        torch.Size([2, 7, 16])
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 5,
        causal: bool = False,
    ) -> None:
        super().__init__()
        if not causal and kernel_size % 2 == 0:
            raise ValueError(
                f"Non-causal LIVConv requires an odd kernel_size, got {kernel_size}."
            )

        self.kernel_size = kernel_size
        self.causal = causal

        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        padding = (kernel_size - 1) if causal else (kernel_size // 2)
        self.depthwise_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            padding=padding,
            groups=d_model,
            bias=False,
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""
        forward(hidden_states, attention_mask=None) -> Tensor

        Apply the LIVConv local mixing.

        Args:
            hidden_states (Tensor): Input tensor of shape
                :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.
            attention_mask (Tensor, optional): Binary mask of shape
                :math:`(\text{batch\_size}, \text{seq\_len})` with ``1`` for
                real tokens and ``0`` for padding. Default: ``None``.

        Returns:
            Tensor: Mixed tensor of the same shape as ``hidden_states``.
        """
        # hidden_states: (batch_size, seq_len, d_model)
        seq_len = hidden_states.size(1)

        projected = self.in_proj(hidden_states)
        input_gate, output_gate, value = projected.chunk(3, dim=-1)

        # Zero out padded tokens before convolution so padding never bleeds into
        # neighboring real tokens
        gated_value = input_gate * value
        if attention_mask is not None:
            valid_token_mask = attention_mask.bool().unsqueeze(-1)
            gated_value = gated_value.masked_fill(~valid_token_mask, 0.0)

        # Conv1d operates on (batch_size, channels, seq_len)
        conv_input = gated_value.transpose(1, 2)
        conv_output = self.depthwise_conv(conv_input)
        if self.causal:
            conv_output = conv_output[:, :, :seq_len]
        conv_output = conv_output.transpose(1, 2)

        mixed_states = output_gate * conv_output
        return self.out_proj(mixed_states)
