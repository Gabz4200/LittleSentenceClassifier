r"""Tests for the sequence-mixing and normalization building blocks."""

import pytest
import torch

from littlesentenceclassifier.config import ClassifierConfig
from littlesentenceclassifier.models.classifier import HybridBackboneBlock
from littlesentenceclassifier.models.components import (
    DynamicChunker,
    LIVConvMixer,
    MinGRUMixer,
    SandwichResidual,
    SwiGLUFeedForward,
)


def _make_mask(batch_size: int, seq_len: int, valid_lengths: list[int]) -> torch.Tensor:
    mask = torch.zeros(batch_size, seq_len, dtype=torch.long)
    for i, length in enumerate(valid_lengths):
        mask[i, :length] = 1
    return mask


def test_livconv_mixer_shape_zero_input_and_garbage_invariant_padding() -> None:
    mixer = LIVConvMixer(d_model=16, kernel_size=3)
    x = torch.randn(2, 7, 16)
    out = mixer(x)
    assert out.shape == (2, 7, 16)
    assert torch.isfinite(out).all()
    # Every layer is bias-free, so zero input maps to zero output.
    assert torch.equal(mixer(torch.zeros(1, 5, 16)), torch.zeros(1, 5, 16))

    # Garbage written at padded positions must not change outputs at real positions.
    mask = _make_mask(2, 7, [3, 2])
    dirty = x.clone()
    dirty[0, 3:] = 999.0
    dirty[1, 2:] = -123.0
    clean = mixer(x, attention_mask=mask)
    corrupted = mixer(dirty, attention_mask=mask)
    assert torch.equal(clean[0, :3], corrupted[0, :3])
    assert torch.equal(clean[1, :2], corrupted[1, :2])


def test_livconv_causal_flag_rejects_even_kernel() -> None:
    with pytest.raises(ValueError, match="odd kernel_size"):
        LIVConvMixer(d_model=8, kernel_size=4, causal=False)
    # Causal even kernels are allowed (left padding).
    LIVConvMixer(d_model=8, kernel_size=4, causal=True)


def test_mingru_shapes_and_padding_invariance() -> None:
    x = torch.randn(2, 7, 16)
    assert MinGRUMixer(d_model=16, bidirectional=False)(x).shape == (2, 7, 16)
    assert MinGRUMixer(d_model=16, bidirectional=True)(x).shape == (2, 7, 16)
    # Deterministic: identical inputs give identical outputs.
    forward = MinGRUMixer(d_model=16, bidirectional=False)
    assert torch.equal(forward(x), forward(x.clone()))

    mask = _make_mask(2, 7, [3, 2])
    dirty = x.clone()
    dirty[0, 3:] = 5.0
    dirty[1, 2:] = -7.0
    mixer = MinGRUMixer(d_model=16)
    clean = mixer(x, attention_mask=mask)
    corrupted = mixer(dirty, attention_mask=mask)
    # The backward scan is confined to the valid prefix: real positions are invariant.
    assert torch.equal(clean[0, :3], corrupted[0, :3])
    assert torch.equal(clean[1, :2], corrupted[1, :2])


def test_swiglu_feed_forward_shape_and_zero_input() -> None:
    ffn = SwiGLUFeedForward(d_model=16, expansion_factor=2.0)
    x = torch.randn(2, 5, 16)
    out = ffn(x)
    assert out.shape == (2, 5, 16)
    assert torch.isfinite(out).all()
    assert torch.equal(ffn(torch.zeros(1, 3, 16)), torch.zeros(1, 3, 16))


def test_sandwich_residual_passes_residual_through_when_update_is_zero() -> None:
    class ZeroUpdate(torch.nn.Module):
        def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
            return torch.zeros_like(x)

    residual = torch.randn(2, 4, 16)
    layer = SandwichResidual(d_model=16, sublayer=ZeroUpdate(), dropout=0.0)
    assert torch.equal(layer(residual), residual)


def test_hybrid_backbone_block_mixer_types_and_shape() -> None:
    x = torch.randn(2, 5, 16)
    mask = _make_mask(2, 5, [3, 4])

    config = ClassifierConfig(d_model=16, num_layers=1, layer_pattern=("livconv",))
    block = HybridBackboneBlock(config, "livconv")
    assert block(x, attention_mask=mask).shape == (2, 5, 16)

    config = ClassifierConfig(d_model=16, num_layers=1, layer_pattern=("mingru",))
    block = HybridBackboneBlock(config, "mingru")
    assert block(x, attention_mask=mask).shape == (2, 5, 16)

    with pytest.raises(ValueError, match="Unknown mixer_type"):
        HybridBackboneBlock(config, "nope")  # type: ignore[arg-type]


def test_dynamic_chunker_shapes_and_min_one_chunk() -> None:
    config = ClassifierConfig(d_model=16, vocab_size=300, chunk_encoder_layers=1)
    chunker = DynamicChunker(config)
    torch.manual_seed(0)
    x = torch.randn(3, 12, 16)
    mask = torch.tensor([[1] * 12, [1] * 8 + [0] * 4, [0] * 12], dtype=torch.long)

    encoder_states = chunker.encode(x, mask)
    assert encoder_states.shape == (3, 12, 16)

    p, b = chunker.route(encoder_states, mask)
    assert p.shape == (3, 12) and b.shape == (3, 12)
    assert b.dtype == torch.long
    assert torch.isfinite(p).all()
    assert (p >= 0.0).all() and (p <= 1.0).all()
    assert (p[:, 0] == 1.0).all()  # p_1 = 1.0
    assert (b[mask == 0] == 0).all()  # padded positions are never boundaries
    assert b[0, 0] == 1 and b[1, 0] == 1  # non-empty rows start a chunk

    chunks, chunk_mask, p_c = chunker.downsample(encoder_states, b, p)
    assert chunks.shape[0] == 3 and chunks.shape[2] == 16
    assert chunk_mask.shape == p_c.shape == (3, chunks.shape[1])
    assert int(chunk_mask[0].sum()) >= 1
    assert int(chunk_mask[1].sum()) >= 1
    assert int(chunk_mask[2].sum()) == 0  # fully padded row gets a zero chunk

    output = chunker.dechunk(chunks, p_c, b, p, encoder_states, mask)
    assert output.shape == x.shape
    assert torch.isfinite(output).all()
    assert (output[mask == 0] == 0).all()


def test_dynamic_chunker_padding_invariance() -> None:
    config = ClassifierConfig(d_model=16, vocab_size=300, chunk_encoder_layers=1)
    chunker = DynamicChunker(config).eval()
    torch.manual_seed(0)
    x = torch.randn(2, 12, 16)
    mask = torch.tensor([[1] * 12, [1] * 7 + [0] * 5], dtype=torch.long)
    dirty = x.clone()
    dirty[1, 7:] = torch.randn(5, 16)  # garbage at padded positions

    with torch.no_grad():
        clean_states = chunker.encode(x, mask)
        dirty_states = chunker.encode(dirty, mask)
        p_clean, b_clean = chunker.route(clean_states, mask)
        p_dirty, b_dirty = chunker.route(dirty_states, mask)

    valid = mask.bool()
    assert torch.equal(b_clean[valid], b_dirty[valid])
    assert torch.allclose(p_clean[valid], p_dirty[valid], atol=1e-6)

    chunks_clean, cm_clean, pc_clean = chunker.downsample(
        clean_states, b_clean, p_clean
    )
    chunks_dirty, cm_dirty, pc_dirty = chunker.downsample(
        dirty_states, b_dirty, p_dirty
    )
    assert torch.equal(cm_clean, cm_dirty)
    assert torch.allclose(chunks_clean, chunks_dirty, atol=1e-6)
    assert torch.allclose(pc_clean, pc_dirty, atol=1e-6)

    out_clean = chunker.dechunk(
        chunks_clean, pc_clean, b_clean, p_clean, clean_states, mask
    )
    out_dirty = chunker.dechunk(
        chunks_dirty, pc_dirty, b_dirty, p_dirty, dirty_states, mask
    )
    assert torch.allclose(out_clean[valid], out_dirty[valid], atol=1e-6)
    assert (out_clean[~valid] == 0).all()


def test_dynamic_chunker_ratio_loss_formula_and_gradient() -> None:
    b = torch.tensor([[1, 0, 1, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.long)
    p = torch.tensor(
        [[1.0, 0.2, 0.9, 0.1, 0.4], [1.0, 0.3, 0.2, 0.5, 0.1]],
        requires_grad=True,
    )
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.long)
    target_ratio = 4.0

    loss = DynamicChunker.ratio_loss(b, p, mask, target_ratio)

    # Hand computation over the 8 valid positions:
    # F = 3/8, G = 4.1/8, L = N/(N-1) * ((N-1)FG + (1-F)(1-G)).
    boundary_rate = 3 / 8
    prob_rate = 4.1 / 8
    expected = (target_ratio / (target_ratio - 1.0)) * (
        (target_ratio - 1.0) * boundary_rate * prob_rate
        + (1.0 - boundary_rate) * (1.0 - prob_rate)
    )
    assert torch.allclose(loss, torch.tensor(expected), atol=1e-6)

    # G carries the gradient (b is non-differentiable).
    loss.backward()
    assert p.grad is not None
    assert torch.isfinite(p.grad).all()


def test_dynamic_chunker_rejects_invalid_target_ratio() -> None:
    with pytest.raises(ValueError, match="chunk_target_ratio"):
        DynamicChunker(ClassifierConfig(d_model=16, chunk_target_ratio=1))
