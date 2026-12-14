r"""
Minimal GRU (minGRU) sequence mixers computed via a parallel log-space prefix scan.

    z_t       = sigmoid(W_z x_t)
    h_tilde_t = g(W_h x_t)
    h_t       = (1 - z_t) * h_{t-1} + z_t * h_tilde_t
"""

import torch
import torch.nn.functional as F
from torch import nn


class MinGRUScan(nn.Module):
    r"""
    MinGRUScan(d_model, hidden_dim)

    Single-direction Minimal GRU (Feng et al., 2024) computed via a parallel
    log-space prefix scan.

    Args:
        d_model (int): Input feature dimension.
        hidden_dim (int): Hidden (candidate) feature dimension.

    Returns:
        Tensor: Candidate-state sequence of shape
        :math:`(\text{batch\_size}, \text{seq\_len}, \text{hidden\_dim})`.

    .. note::
        The prefix scan runs in float32 for numerical stability under bf16/fp16
        inputs; the result is cast back to the input dtype.

    .. _minGRU:
        https://arxiv.org/abs/2406.05181
    """

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.to_gate_and_candidate = nn.Linear(d_model, 2 * hidden_dim, bias=False)

    @staticmethod
    def _log_positive_activation(logits: torch.Tensor) -> torch.Tensor:
        r"""
        _log_positive_activation(logits) -> Tensor

        Log-space form of :math:`g(x) = x + 0.5` when ``x >= 0``, else
        :math:`\text{sigmoid}(x)`, guaranteeing strictly positive candidate
        states for numerically stable log-scans.

        Args:
            logits (Tensor): Candidate logits of any shape.

        Returns:
            Tensor: Log of the positive activation, same shape as ``logits``.
        """
        return torch.where(
            logits >= 0,
            torch.log(F.relu(logits) + 0.5),
            -F.softplus(-logits),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        r"""
        forward(hidden_states) -> Tensor

        Run the forward minGRU scan over the sequence.

        Args:
            hidden_states (Tensor): Input tensor of shape
                :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.

        Returns:
            Tensor: Output tensor of shape
            :math:`(\text{batch\_size}, \text{seq\_len}, \text{hidden\_dim})`.
        """
        # hidden_states: (batch_size, seq_len, d_model)
        gate_logits, candidate_logits = self.to_gate_and_candidate(hidden_states).chunk(
            2, dim=-1
        )

        # Run prefix scan in float32 for numerical stability under bf16/fp16
        original_dtype = hidden_states.dtype
        gate_logits = gate_logits.float()
        candidate_logits = candidate_logits.float()

        log_decay = -F.softplus(gate_logits)  # log(1 - z_t)
        log_input_scale = -F.softplus(-gate_logits)  # log(z_t)
        log_candidate = self._log_positive_activation(candidate_logits)

        log_weighted_inputs = log_input_scale + log_candidate
        cumulative_log_decay = torch.cumsum(log_decay, dim=1)

        log_states = cumulative_log_decay + torch.logcumsumexp(
            log_weighted_inputs - cumulative_log_decay, dim=1
        )
        return torch.exp(log_states).to(original_dtype)


class MinGRUMixer(nn.Module):
    r"""
    MinGRUMixer(d_model, expansion_factor=1.5, bidirectional=True)

    Bidirectional (or unidirectional) minGRU sequence mixer.

    Args:
        d_model (int): Input and output feature dimension.
        expansion_factor (float, optional): Expansion factor for the inner
            hidden dimension. Default: ``1.5``.
        bidirectional (bool, optional): If ``True``, run forward and backward
            scans and concatenate their outputs. Default: ``True``.

    Returns:
        Tensor: Output tensor of the same shape as the input,
        :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.

    Examples::
        >>> import torch
        >>> mixer = MinGRUMixer(d_model=16, bidirectional=True)
        >>> x = torch.randn(2, 7, 16)
        >>> mixer(x).shape
        torch.Size([2, 7, 16])
    """

    def __init__(
        self,
        d_model: int,
        expansion_factor: float = 1.5,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        inner_dim = int(d_model * expansion_factor)

        self.forward_scan = MinGRUScan(d_model, inner_dim)
        if bidirectional:
            self.backward_scan = MinGRUScan(d_model, inner_dim)
            self.out_proj = nn.Linear(2 * inner_dim, d_model, bias=False)
        else:
            self.out_proj = nn.Linear(inner_dim, d_model, bias=False)

    @staticmethod
    def _reverse_valid_tokens(
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        r"""
        _reverse_valid_tokens(hidden_states, attention_mask) -> Tensor

        Reverse only the valid prefix tokens per sequence so right-padding
        stays at the end and never contaminates the backward recurrent scan.

        Args:
            hidden_states (Tensor): Input tensor of shape
                :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.
            attention_mask (Tensor, optional): Binary mask of shape
                :math:`(\text{batch\_size}, \text{seq\_len})`.

        Returns:
            Tensor: Reversed tensor of the same shape as ``hidden_states``.
        """
        if attention_mask is None:
            return torch.flip(hidden_states, dims=[1])

        _, seq_len, d_model = hidden_states.shape
        valid_lengths = attention_mask.long().sum(dim=1).clamp(min=1)  # (batch_size,)

        positions = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        reversed_indices = torch.where(
            positions < valid_lengths.unsqueeze(1),
            valid_lengths.unsqueeze(1) - 1 - positions,
            positions,
        )
        gather_index = reversed_indices.unsqueeze(-1).expand(-1, -1, d_model)
        return torch.gather(hidden_states, dim=1, index=gather_index)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""
        forward(hidden_states, attention_mask=None) -> Tensor

        Apply the (optionally bidirectional) minGRU mixing.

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
        forward_states = self.forward_scan(hidden_states)

        if not self.bidirectional:
            return self.out_proj(forward_states)

        reversed_input = self._reverse_valid_tokens(hidden_states, attention_mask)
        reversed_output = self.backward_scan(reversed_input)
        backward_states = self._reverse_valid_tokens(reversed_output, attention_mask)

        combined_states = torch.cat([forward_states, backward_states], dim=-1)
        return self.out_proj(combined_states)
