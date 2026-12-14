r"""
Hybrid backbone block: sequence mixer + SwiGLU FFN, each in Sandwich Normalization.
"""

import torch
from torch import nn

from ...config import ClassifierConfig, MixerType
from .conv import LIVConvMixer
from .ffn import SwiGLUFeedForward
from .mingru import MinGRUMixer
from .norm import SandwichResidual


class HybridBackboneBlock(nn.Module):
    r"""
    HybridBackboneBlock(config, mixer_type)

    Single backbone block pairing a sequence mixer (LIVConv or minGRU) and a
    SwiGLU FFN, each wrapped in LFM3 Sandwich Normalization.

    Args:
        config (:class:`~littlesentenceclassifier.config.ClassifierConfig`): Model configuration
            providing ``d_model``, ``conv_kernel_size``, ``causal_conv``,
            ``mingru_expansion``, ``bidirectional_mingru``, ``ffn_expansion``,
            ``norm_eps``, and ``dropout``.
        mixer_type (:class:`~littlesentenceclassifier.config.MixerType`): Either
            ``"livconv"`` or ``"mingru"``.

    Raises:
        ValueError: If ``mixer_type`` is not ``"livconv"`` or ``"mingru"``.

    Returns:
        Tensor: Output tensor of the same shape as ``hidden_states``,
        :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.
    """

    def __init__(
        self,
        config: ClassifierConfig,
        mixer_type: MixerType,
    ) -> None:
        super().__init__()
        if mixer_type == "livconv":
            sequence_mixer: nn.Module = LIVConvMixer(
                d_model=config.d_model,
                kernel_size=config.conv_kernel_size,
                causal=config.causal_conv,
            )
        elif mixer_type == "mingru":
            sequence_mixer = MinGRUMixer(
                d_model=config.d_model,
                expansion_factor=config.mingru_expansion,
                bidirectional=config.bidirectional_mingru,
            )
        else:
            raise ValueError(f"Unknown mixer_type: {mixer_type!r}")

        self.mixer_branch = SandwichResidual(
            d_model=config.d_model,
            sublayer=sequence_mixer,
            norm_eps=config.norm_eps,
            dropout=config.dropout,
        )
        self.ffn_branch = SandwichResidual(
            d_model=config.d_model,
            sublayer=SwiGLUFeedForward(
                d_model=config.d_model,
                expansion_factor=config.ffn_expansion,
            ),
            norm_eps=config.norm_eps,
            dropout=config.dropout,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""
        forward(hidden_states, attention_mask=None) -> Tensor

        Apply the mixer branch followed by the FFN branch.

        Args:
            hidden_states (Tensor): Input tensor of shape
                :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.
            attention_mask (Tensor, optional): Binary mask of shape
                :math:`(\text{batch\_size}, \text{seq\_len})`. Default: ``None``.

        Returns:
            Tensor: Output tensor of the same shape as ``hidden_states``.
        """
        # hidden_states: (batch_size, seq_len, d_model)
        hidden_states = self.mixer_branch(hidden_states, attention_mask=attention_mask)
        hidden_states = self.ffn_branch(hidden_states)
        return hidden_states
