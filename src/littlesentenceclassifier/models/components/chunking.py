r"""
H-Net dynamic chunking for byte-level hierarchical sequence modeling.

Implements the encoder, routing, downsampling, smoothing/dechunking, and
ratio loss from "Dynamic Chunking for End-to-End Hierarchical Sequence
Modeling" (Hwang et al., arXiv 2507.07955), adapted to the hybrid
LIVConv + minGRU classifier: the encoder uses LIVConv
:class:`~littlesentenceclassifier.models.components.backbone.HybridBackboneBlock`
layers instead of Mamba-2, and no decoder network is needed for
classification.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from ...config import ClassifierConfig
from .backbone import HybridBackboneBlock


class DynamicChunker(nn.Module):
    r"""
    DynamicChunker(config)

    Learned dynamic chunk boundary detection over a byte-level sequence.

    The encoder contextualizes byte embeddings, a router scores pairwise
    boundary probabilities :math:`p_t \in [0,1]`, the downsampler gathers
    boundary positions into chunk vectors for the main backbone, and the
    dechunker maps the chunk-level output back to byte resolution with a
    causal smoothing EMA and a straight-through upsampler.

    Args:
        config (:class:`~littlesentenceclassifier.config.ClassifierConfig`): Model
            configuration providing ``d_model``, ``conv_kernel_size``,
            ``causal_conv``, ``ffn_expansion``, ``norm_eps``, ``dropout``,
            ``chunk_encoder_layers``, ``chunk_boundary_threshold``, and
            ``chunk_target_ratio``.

    Raises:
        ValueError: If ``config.chunk_target_ratio <= 1`` (the ratio loss
            divides by :math:`N - 1`).

    .. _H-Net:
        https://arxiv.org/abs/2507.07955
    """

    def __init__(self, config: ClassifierConfig) -> None:
        super().__init__()
        if config.chunk_target_ratio <= 1:
            raise ValueError(
                f"chunk_target_ratio must be > 1, got {config.chunk_target_ratio}."
            )
        d_model = config.d_model
        self.threshold = config.chunk_boundary_threshold
        self.target_ratio = config.chunk_target_ratio

        # Encoder network: contextualize byte embeddings before routing.
        self.encoder_blocks = nn.ModuleList(
            [
                HybridBackboneBlock(config=config, mixer_type="livconv")
                for _ in range(config.chunk_encoder_layers)
            ]
        )
        # Norm balance: RMSNorm at the end of the encoder network.
        self.encoder_norm = nn.RMSNorm(d_model, eps=config.norm_eps)

        # Router projections (bias-free): q_t = W_q x_t, k_t = W_k x_t.
        self.query_proj = nn.Linear(d_model, d_model, bias=False)
        self.key_proj = nn.Linear(d_model, d_model, bias=False)

        # Dechunk residual (eq 3): Linear on the residual path only, kept
        # close to zero so the decoder starts near an identity mapping.
        self.dechunk_residual = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.dechunk_residual.weight)
        nn.init.zeros_(self.dechunk_residual.bias)

    def encode(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""
        encode(hidden_states, attention_mask=None) -> Tensor

        Run the encoder network over the byte-level sequence.

        Args:
            hidden_states (Tensor): Byte embeddings of shape
                :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.
            attention_mask (Tensor, optional): Binary mask of shape
                :math:`(\text{batch\_size}, \text{seq\_len})`. Default: ``None``.

        Returns:
            Tensor: Encoder output :math:`\hat{x}` of the same shape as the
            input.
        """
        for block in self.encoder_blocks:
            hidden_states = block(hidden_states, attention_mask=attention_mask)
        return self.encoder_norm(hidden_states)

    def route(
        self,
        encoder_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        route(encoder_states, attention_mask) -> (p, b)

        Score boundary probabilities and extract hard boundaries.

        Computes :math:`p_t = \frac{1}{2}(1 - \cos(q_t, k_{t-1}))` with
        :math:`p_1 = 1.0` (the sequence always starts with a boundary), then
        thresholds at :math:`\tau` restricted to valid (non-padded) positions.

        Args:
            encoder_states (Tensor): Encoder output :math:`\hat{x}` of shape
                :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.
            attention_mask (Tensor): Binary mask of shape
                :math:`(\text{batch\_size}, \text{seq\_len})`.

        Returns:
            tuple[Tensor, Tensor]: The boundary probabilities
            :math:`p` and hard boundaries :math:`b`, each of shape
            :math:`(\text{batch\_size}, \text{seq\_len})`; ``b`` is ``long``.
        """
        query = self.query_proj(encoder_states)
        key = self.key_proj(encoder_states)
        # cos(q_t, k_{t-1}) for t >= 2; p_1 is fixed at 1.0.
        cos = F.cosine_similarity(query[:, 1:], key[:, :-1], dim=-1)
        p_tail = 0.5 * (1.0 - cos)
        first = encoder_states.new_ones(encoder_states.shape[0], 1)
        p = torch.cat([first, p_tail], dim=1)
        b = ((p >= self.threshold) & attention_mask.bool()).long()
        return p, b

    def downsample(
        self,
        encoder_states: torch.Tensor,
        b: torch.Tensor,
        p: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""
        downsample(encoder_states, b, p) -> (chunks, chunk_mask, p_c)

        Gather boundary positions into fixed-width chunk tensors.

        Args:
            encoder_states (Tensor): Encoder output :math:`\hat{x}` of shape
                :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`.
            b (Tensor): Hard boundaries of shape
                :math:`(\text{batch\_size}, \text{seq\_len})`.
            p (Tensor): Boundary probabilities of the same shape as ``b``.

        Returns:
            tuple[Tensor, Tensor, Tensor]: ``(chunks, chunk_mask, p_c)`` where
            ``chunks`` has shape :math:`(\text{batch\_size}, \text{n\_chunks}, \text{d\_model})`,
            ``chunk_mask`` is :math:`(\text{batch\_size}, \text{n\_chunks})`
            with ``1`` for real chunks, and ``p_c`` gathers ``p`` at the same
            boundary positions (padded with ``0``).

        .. note::
            Every non-empty sequence yields at least one chunk because
            :math:`p_1 = 1.0`. Fully padded sequences get a single zero chunk
            with ``chunk_mask == 0``.
        """
        lengths = b.sum(dim=1)
        max_len = int(lengths.max())
        if max_len == 0:
            # All rows empty: one dummy zero chunk each so shapes stay valid.
            batch, _, dim = encoder_states.shape
            return (
                encoder_states.new_zeros(batch, 1, dim),
                b.new_zeros(batch, 1),
                p.new_zeros(batch, 1),
            )

        chunk_rows: list[torch.Tensor] = []
        p_rows: list[torch.Tensor] = []
        for row in range(encoder_states.shape[0]):
            idx = b[row].nonzero(as_tuple=False).squeeze(-1)
            chunk_rows.append(encoder_states[row].index_select(0, idx))
            p_rows.append(p[row].index_select(0, idx))
        chunks = pad_sequence(chunk_rows, batch_first=True, padding_value=0.0)
        p_c = pad_sequence(p_rows, batch_first=True, padding_value=0.0)
        chunk_mask = (
            torch.arange(max_len, device=b.device) < lengths.unsqueeze(1)
        ).long()
        return chunks, chunk_mask, p_c

    @staticmethod
    def ratio_loss(
        b: torch.Tensor,
        p: torch.Tensor,
        attention_mask: torch.Tensor,
        target_ratio: float,
    ) -> torch.Tensor:
        r"""
        ratio_loss(b, p, attention_mask, target_ratio) -> Tensor

        Compute the chunking ratio loss (eq 10) encouraging the realized
        chunk rate to match the target compression ratio.

        :math:`\mathcal{L}_{\text{ratio}} = \frac{N}{N-1}\left((N-1)FG + (1-F)(1-G)\right)`
        with :math:`F = \text{mean}(b)` and :math:`G = \text{mean}(p)` over
        valid positions. ``b`` carries no gradient; ``G`` does.

        Args:
            b (Tensor): Hard boundaries of shape
                :math:`(\text{batch\_size}, \text{seq\_len})`.
            p (Tensor): Boundary probabilities of the same shape as ``b``.
            attention_mask (Tensor): Binary mask of the same shape.
            target_ratio (float): Target compression ratio :math:`N` (> 1).

        Returns:
            Tensor: Scalar ratio loss.
        """
        mask = attention_mask.float()
        denom = mask.sum().clamp_min(1.0)
        boundary_rate = (b.float() * mask).sum() / denom
        prob_rate = (p * mask).sum() / denom
        n = float(target_ratio)
        return (n / (n - 1.0)) * (
            (n - 1.0) * boundary_rate * prob_rate
            + (1.0 - boundary_rate) * (1.0 - prob_rate)
        )

    def dechunk(
        self,
        chunks: torch.Tensor,
        p_c: torch.Tensor,
        b: torch.Tensor,
        p: torch.Tensor,
        encoder_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        dechunk(chunks, p_c, b, p, encoder_states, attention_mask) -> Tensor

        Map chunk-level backbone output back to byte resolution.

        Smooths the chunk vectors with the causal EMA
        :math:`\bar{z}_t = P_t \hat{z}_t + (1 - P_t) \bar{z}_{t-1}`,
        expands them to every byte via the chunk index
        :math:`\sum_{k \le t} b_k`, applies the straight-through upsampler
        :math:`\mathsf{STE}(c_t) = c_t + \text{stopgrad}(1 - c_t)` (forward
        value ``1.0``), and adds the encoder residual
        :math:`\mathsf{Linear}(\hat{x}_t)` (eq 3).

        Args:
            chunks (Tensor): Chunk-level backbone output of shape
                :math:`(\text{batch\_size}, \text{n\_chunks}, \text{d\_model})`.
            p_c (Tensor): Boundary probabilities gathered at chunk positions,
                padded with ``0`` (padded rows leave the EMA unchanged, so no
                chunk mask is required here).
            b (Tensor): Hard boundaries of shape
                :math:`(\text{batch\_size}, \text{seq\_len})`.
            p (Tensor): Byte-level boundary probabilities, same shape as ``b``.
            encoder_states (Tensor): Encoder output :math:`\hat{x}` at byte
                resolution.
            attention_mask (Tensor): Byte-level binary mask.

        Returns:
            Tensor: Byte-resolution output of shape
            :math:`(\text{batch\_size}, \text{seq\_len}, \text{d\_model})`,
            with padded positions zeroed.
        """
        # Causal smoothing EMA at chunk resolution. Padded chunk rows carry
        # p_c = 0, so they pass the running state through unchanged.
        conf = p_c.unsqueeze(-1)
        running = chunks.new_zeros(chunks.shape[0], chunks.shape[2])
        smoothed: list[torch.Tensor] = []
        for step in range(chunks.shape[1]):
            running = conf[:, step] * chunks[:, step] + (1.0 - conf[:, step]) * running
            smoothed.append(running)
        z_bar = torch.stack(smoothed, dim=1)

        # Causal expansion: byte t belongs to chunk cumsum(b)_t - 1. Padded
        # bytes keep b = 0, so the index stays within real chunk bounds.
        chunk_idx = (b.cumsum(dim=1) - 1).clamp(min=0)
        z_tilde = z_bar.gather(
            1, chunk_idx.unsqueeze(-1).expand(-1, -1, z_bar.shape[-1])
        )

        # Straight-through upsampler: c = p on boundaries else 1 - p.
        c = torch.where(b.bool(), p, 1.0 - p)
        c_ste = c + (1.0 - c).detach()
        upsampled = c_ste.unsqueeze(-1) * z_tilde

        output = upsampled + self.dechunk_residual(encoder_states)
        return output * attention_mask.unsqueeze(-1).to(output.dtype)
