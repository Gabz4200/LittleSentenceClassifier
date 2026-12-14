r"""
LFM3-style Sandwich (Peri-RMSNorm) residual wrapper.
"""

import torch
from torch import nn


class SandwichResidual(nn.Module):
    r"""
    SandwichResidual(d_model, sublayer, norm_eps=1e-6, dropout=0.0)

    LFM3-style Sandwich (Peri-RMSNorm) residual wrapper:

        output = residual + dropout(post_norm(sublayer(pre_norm(residual), **kwargs)))

    Placing independent :class:`~torch.nn.RMSNorm` layers both before and after
    the sublayer inside the residual branch keeps the residual stream
    unnormalized while bounding the magnitude of every residual update across
    depth.

    Args:
        d_model (int): Feature dimension of the input and output tensors.
        sublayer (:class:`torch.nn.Module`): The sublayer wrapped by the residual.
        norm_eps (float, optional): Epsilon for the RMSNorm layers.
            Default: ``1e-6``.
        dropout (float, optional): Dropout probability applied to the bounded
            sublayer update. Default: ``0.0``.

    Returns:
        torch.Tensor: Tensor of the same shape as ``residual``,
        :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.

    .. note::
        The residual stream itself is never normalized; only the sublayer
        update is normalized before being added back.

    Examples::
        >>> import torch
        >>> from torch import nn
        >>> layer = SandwichResidual(d_model=16, sublayer=nn.Identity())
        >>> x = torch.randn(2, 5, 16)
        >>> layer(x).shape
        torch.Size([2, 5, 16])
    """

    def __init__(
        self,
        d_model: int,
        sublayer: nn.Module,
        norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.pre_norm = nn.RMSNorm(d_model, eps=norm_eps)
        self.sublayer = sublayer
        self.post_norm = nn.RMSNorm(d_model, eps=norm_eps)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, residual: torch.Tensor, **sublayer_kwargs: object
    ) -> torch.Tensor:
        r"""
        forward(residual, **sublayer_kwargs) -> Tensor

        Apply the sandwich residual update.

        Args:
            residual (Tensor): Input tensor of shape
                :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.
            **sublayer_kwargs: Additional keyword arguments forwarded to the
                wrapped sublayer's forward.

        Returns:
            Tensor: Output tensor of the same shape as ``residual``.
        """
        # residual: (batch_size, seq_len, d_model)
        normalized_input = self.pre_norm(residual)
        sublayer_output = self.sublayer(normalized_input, **sublayer_kwargs)
        bounded_update = self.dropout(self.post_norm(sublayer_output))
        return residual + bounded_update
