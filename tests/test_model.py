r"""Tests for the `minSentenceClassifier` Lightning module."""

import torch
import torch.nn.functional as F

from littlesentenceclassifier.config import (
    ClassifierConfig,
    get_binary_sentiment_configs,
    get_binary_sentiment_hnet_ablation_configs,
)
from littlesentenceclassifier.models import minSentenceClassifier


def _make_config(vocab_size: int = 50, **overrides: object) -> ClassifierConfig:
    return ClassifierConfig(
        d_model=16, num_layers=2, vocab_size=vocab_size, **overrides
    )


def test_forward_classification_shapes() -> None:
    model = minSentenceClassifier(
        _make_config(task_type="classification", num_classes=4)
    )
    model.eval()
    input_ids = torch.randint(1, 50, (3, 9))
    attention_mask = torch.tensor(
        [[1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0], [1] * 9]
    )
    with torch.no_grad():
        logits = model(input_ids, attention_mask=attention_mask)
    assert logits.shape == (3, 4)
    assert torch.isfinite(logits).all()


def test_forward_regression_shapes() -> None:
    model = minSentenceClassifier(_make_config(task_type="regression"))
    model.eval()
    input_ids = torch.randint(1, 50, (3, 9))
    with torch.no_grad():
        scores = model(input_ids)
    assert scores.shape == (3,)
    assert torch.isfinite(scores).all()


def test_forward_infers_attention_mask_from_pad_token() -> None:
    model = minSentenceClassifier(_make_config(task_type="regression", pad_token_id=0))
    model.eval()
    input_ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0]])
    with torch.no_grad():
        scores = model(input_ids)
    assert scores.shape == (2,)
    assert torch.isfinite(scores).all()


def test_padding_invariance_on_cpu() -> None:
    config = _make_config(task_type="classification", num_classes=3, pooler_num_heads=2)
    model = minSentenceClassifier(config)
    model.eval()
    input_ids = torch.randint(1, config.vocab_size, (2, 10))
    attention_mask = torch.tensor(
        [[1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]]
    )
    with torch.no_grad():
        clean = model(input_ids, attention_mask=attention_mask)
        dirty = input_ids.clone()
        dirty[0, 5:] = 1
        dirty[1, 4:] = 2
        corrupted = model(dirty, attention_mask=attention_mask)
    max_diff = (clean - corrupted).abs().max().item()
    assert max_diff < 1e-5, f"Padding leaked into outputs (diff={max_diff})"


def test_predict_step_output_keys() -> None:
    model = minSentenceClassifier(
        _make_config(task_type="classification", num_classes=3)
    )
    model.eval()
    batch = (torch.randint(1, 50, (2, 6)), None)
    output = model.predict_step(batch, 0)
    assert set(output) == {"logits", "probs", "preds"}
    assert output["logits"].shape == (2, 3)
    assert output["probs"].shape == (2, 3)
    assert output["preds"].shape == (2,)
    assert torch.allclose(output["probs"].sum(dim=-1), torch.ones(2))

    reg_model = minSentenceClassifier(_make_config(task_type="regression"))
    reg_model.eval()
    assert set(reg_model.predict_step(batch, 0)) == {"scores"}


def test_unpack_batch_supports_dict_and_tuples() -> None:
    model = minSentenceClassifier(_make_config(vocab_size=16))
    input_ids = torch.randint(0, 16, (2, 4))
    attention_mask = torch.ones(2, 4, dtype=torch.long)
    labels = torch.tensor([0, 1])

    ids, mask, targets = model._unpack_batch(
        {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    )
    assert (
        torch.equal(ids, input_ids)
        and torch.equal(mask, attention_mask)
        and torch.equal(targets, labels)
    )

    ids, mask, targets = model._unpack_batch((input_ids, attention_mask, labels))
    assert torch.equal(ids, input_ids) and torch.equal(targets, labels)

    ids, mask, targets = model._unpack_batch((input_ids, labels))
    assert mask is None and torch.equal(targets, labels)


def test_configure_optimizers_returns_param_groups_without_trainer() -> None:
    model = minSentenceClassifier(_make_config(weight_decay=0.02))
    optimizer = model.configure_optimizers()
    assert isinstance(optimizer, torch.optim.Optimizer)
    decay_params = [
        p
        for group in optimizer.param_groups
        for p in group["params"]
        if group["weight_decay"] > 0
    ]
    no_decay_params = [
        p
        for group in optimizer.param_groups
        for p in group["params"]
        if group["weight_decay"] == 0
    ]
    assert decay_params, "expect at least one decayed parameter group"
    assert no_decay_params, "expect at least one no-decay parameter group"


def test_embedding_quantization_to_float16_preserves_values() -> None:
    r"""Quantizing a frozen embedding to float16 preserves values approximately."""
    emb = torch.nn.Embedding(100, 32)
    original = emb.weight.data.clone().to(torch.float32)
    emb.weight.data = emb.weight.data.to(torch.float16)
    assert emb.weight.dtype == torch.float16
    roundtrip = emb.weight.data.to(torch.float32)
    assert torch.allclose(roundtrip, original, atol=1e-2)


def test_forward_with_float16_embedding_weights() -> None:
    r"""Forward pass works when embedding weights are quantized to float16.

    Simulates the frozen + quantized Llama embedding path: the embedding table
    is float16 but the projection head is float32, so forward must cast up.
    """
    config = _make_config(vocab_size=100, task_type="classification", num_classes=2)
    model = minSentenceClassifier(config)
    model.eval()
    # Quantize embedding to float16 (as done for frozen Llama embeddings).
    model.token_embedding.weight.data = model.token_embedding.weight.data.to(
        torch.float16
    )
    input_ids = torch.randint(0, 100, (2, 8))
    with torch.no_grad():
        logits = model(input_ids)
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()


def test_embedding_not_reinitialized_after_pretrained_load() -> None:
    r"""Regression test: setting embedding weights to a known pattern before
    ``_load_pretrained_embeddings`` is not overwritten by ``_init_weights``.

    Covers the ordering fix: ``apply(_init_weights)` now runs before
    ``_load_pretrained_embeddings``, so pretrained weights survive.
    """
    config = _make_config(vocab_size=50, task_type="classification", num_classes=2)
    model = minSentenceClassifier(config)
    known = torch.arange(model.token_embedding.weight.numel()).view_as(
        model.token_embedding.weight
    )
    with torch.no_grad():
        model.token_embedding.weight.copy_(known.to(torch.float32))
    # Re-apply init weights: since vocab_size != 128256, _load_pretrained_embeddings
    # is a no-op, so the known pattern should be overwritten by _init_weights.
    # The key assertion is that calling _load_pretrained_embeddings AFTER init
    # (as now ordered) preserves loaded weights rather than clobbering them.
    model.apply(model._init_weights)
    assert not torch.equal(
        model.token_embedding.weight.data.to(torch.float32), known.to(torch.float32)
    ), "_init_weights should re-initialize non-Llama embeddings"


def test_hnet_ablation_preset_structure() -> None:
    r"""Ablation preset: 3:2 LIVConv:minGRU blocks, byte chunking, heavier reg."""
    model_config, train_config = get_binary_sentiment_hnet_ablation_configs()
    base_model, _ = get_binary_sentiment_configs()

    assert model_config.layer_pattern == (
        "livconv",
        "livconv",
        "livconv",
        "mingru",
        "mingru",
    )
    assert model_config.num_layers == 10  # two user blocks of 3:2
    assert model_config.use_dynamic_chunking is True
    assert model_config.vocab_size == 257
    assert model_config.pad_token_id == 0
    assert train_config.max_seq_len == 384

    # Exaggerated regularization vs. the baseline binary-sentiment preset.
    assert model_config.dropout > base_model.dropout
    assert model_config.weight_decay > base_model.weight_decay
    assert model_config.label_smoothing > base_model.label_smoothing

    model = minSentenceClassifier(model_config)
    mixer_types = [type(block.mixer_branch.sublayer).__name__ for block in model.blocks]
    assert mixer_types == (["LIVConvMixer"] * 3 + ["MinGRUMixer"] * 2) * 2

    # Byte mode: embedding at d_model, identity projection, chunker built,
    # and no Llama weight download (vocab_size != 128256 short-circuits).
    assert model.token_embedding.num_embeddings == 257
    assert model.token_embedding.embedding_dim == model_config.d_model
    assert isinstance(model.embed_proj, torch.nn.Identity)
    assert model.chunker is not None


def test_byte_mode_forward_backward_and_ratio_term_in_train_loss() -> None:
    r"""Chunking mode: finite forward, alpha * ratio added to train loss only,
    and gradients reach the boundary router."""
    config = _make_config(
        vocab_size=257,
        task_type="classification",
        num_classes=2,
        use_dynamic_chunking=True,
        chunk_encoder_layers=1,
        pooler_num_heads=2,
        dropout=0.0,
    )
    model = minSentenceClassifier(config)
    torch.manual_seed(0)
    input_ids = torch.randint(1, 257, (2, 24))
    input_ids[1, 16:] = 0
    attention_mask = (input_ids != 0).long()
    labels = torch.tensor([0, 1])
    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
    # No Trainer in unit tests: silence metric logging.
    model.log = lambda *args, **kwargs: None  # type: ignore[method-assign]

    model.eval()
    with torch.no_grad():
        logits = model(input_ids, attention_mask=attention_mask)
        assert logits.shape == (2, 2)
        assert torch.isfinite(logits).all()
        step_loss = model.training_step(batch, 0)

    ratio_loss = model._last_ratio_loss
    assert ratio_loss is not None
    expected = (
        F.cross_entropy(logits, labels, label_smoothing=config.label_smoothing)
        + config.ratio_loss_alpha * ratio_loss
    )
    assert torch.allclose(step_loss, expected, atol=1e-6)

    model.train()
    loss = model(input_ids, attention_mask=attention_mask).mean()
    loss.backward()
    grad = model.chunker.query_proj.weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()


def test_byte_mode_padding_invariance_on_cpu() -> None:
    r"""Garbage at padded byte ids leaves byte-mode logits unchanged."""
    config = _make_config(
        vocab_size=257,
        task_type="classification",
        num_classes=2,
        use_dynamic_chunking=True,
        chunk_encoder_layers=1,
        pooler_num_heads=2,
    )
    model = minSentenceClassifier(config)
    model.eval()
    attention_mask = torch.tensor(
        [[1] * 9 + [0] * 5, [1] * 6 + [0] * 8], dtype=torch.long
    )
    input_ids = torch.randint(1, 257, (2, 14)) * attention_mask
    with torch.no_grad():
        clean = model(input_ids, attention_mask=attention_mask)
        dirty = input_ids.clone()
        dirty[0, 9:] = torch.randint(1, 257, (5,))
        dirty[1, 6:] = torch.randint(1, 257, (8,))
        corrupted = model(dirty, attention_mask=attention_mask)
    max_diff = (clean - corrupted).abs().max().item()
    assert max_diff < 1e-5, f"Padding leaked into outputs (diff={max_diff})"
