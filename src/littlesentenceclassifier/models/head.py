r"""
Pooling and prediction head: [AttentivePooler -> MLP].
"""

import torch
from torch import nn


class AttentivePooler(nn.Module):
    r"""
    AttentivePooler(d_model, num_heads=4, norm_eps=1e-6, dropout=0.25)

    Learned [CLS] query vector that cross-attends over all non-padded token
    states from the backbone to extract a fixed-size sentence representation.

    Args:
        d_model (int): Feature dimension of the token states.
        num_heads (int, optional): Number of attention heads.
            Default: ``4``.
        norm_eps (float, optional): Epsilon for the output RMSNorm.
            Default: ``1e-6``.
        dropout (float, optional): Dropout probability for the cross-attention.
            Default: ``0.25``.

    Returns:
        Tensor: Pooled sentence representation of shape
        :math:`(\text{batch\_size}, \text{d\_model})`.

    Examples::
        >>> import torch
        >>> pooler = AttentivePooler(d_model=16, num_heads=2)
        >>> x = torch.randn(2, 7, 16)
        >>> pooler(x).shape
        torch.Size([2, 16])
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        norm_eps: float = 1e-6,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.cls_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.output_norm = nn.RMSNorm(d_model, eps=norm_eps)

    def forward(
        self,
        token_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""
        forward(token_states, attention_mask=None) -> Tensor

        Cross-attend the learned [CLS] query over token states.

        Args:
            token_states (Tensor): Backbone states of shape
                :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.
            attention_mask (Tensor, optional): Binary mask of shape
                :math:`(\text{batch\_size}, \text{seq\_len})` with ``1`` for
                real tokens and ``0`` for padding. Default: ``None``.

        Returns:
            Tensor: Pooled representation of shape
            :math:`(\text{batch\_size}, \text{d\_model})`.
        """
        # token_states:   (batch_size, seq_len, d_model)
        # attention_mask: (batch_size, seq_len) with 1 = real token, 0 = pad
        batch_size = token_states.size(0)
        expanded_query = self.cls_query.expand(batch_size, -1, -1)

        # MultiheadAttention expects key_padding_mask=True at padded positions
        key_padding_mask = (
            ~attention_mask.bool() if attention_mask is not None else None
        )

        pooled_cls, _ = self.cross_attention(
            query=expanded_query,
            key=token_states,
            value=token_states,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return self.output_norm(pooled_cls.squeeze(1))  # -> (batch_size, d_model)


class PredictionMLP(nn.Module):
    r"""
    PredictionMLP(d_model, hidden_dim, output_dim, dropout=0.25)

    Two-layer MLP head mapping pooled [CLS] to class logits or scalar score.

    Args:
        d_model (int): Input feature dimension.
        hidden_dim (int): Hidden layer dimension.
        output_dim (int): Number of outputs (class logits or 1 for regression).
        dropout (float, optional): Dropout probability. Default: ``0.25``.

    Returns:
        Tensor: Output logits or scores of shape
        :math:`(\text{batch\_size}, \text{output\_dim})`.

    Examples::
        >>> import torch
        >>> mlp = PredictionMLP(d_model=16, hidden_dim=32, output_dim=4)
        >>> x = torch.randn(2, 16)
        >>> mlp(x).shape
        torch.Size([2, 4])
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, pooled_representation: torch.Tensor) -> torch.Tensor:
        r"""
        forward(pooled_representation) -> Tensor

        Map the pooled representation to output logits or scores.

        Args:
            pooled_representation (Tensor): Pooled [CLS] vector of shape
                :math:`(\text{batch\_size}, \text{d\_model})`.

        Returns:
            Tensor: Output of shape :math:`(\text{batch\_size}, \text{output\_dim})`.
        """
        # pooled_representation: (batch_size, d_model) -> (batch_size, output_dim)
        return self.net(pooled_representation)
