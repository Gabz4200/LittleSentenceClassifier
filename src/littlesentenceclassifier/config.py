r"""
Configuration dataclasses and stage presets for `minSentenceClassifier`.

Stage 1: binary sentiment classification, Stage 2: six-category sentence
classification, Stage 3: humor scoring via continuous regression.
"""

from dataclasses import dataclass
from typing import Literal

TaskType = Literal["classification", "regression"]
MixerType = Literal["livconv", "mingru"]
RegressionLossType = Literal["smooth_l1", "mse"]


@dataclass
class ClassifierConfig:
    r"""
    ClassifierConfig(task_type="classification", vocab_size=30522, num_classes=2, pad_token_id=0, d_model=128, num_layers=4, layer_pattern=("livconv", "mingru"), conv_kernel_size=5, causal_conv=False, mingru_expansion=1.5, bidirectional_mingru=True, ffn_expansion=2.67, norm_eps=1e-6, dropout=0.25, pooler_num_heads=4, head_hidden_dim=None, llama_hidden_size=2048, learning_rate=5e-4, min_lr_ratio=0.05, weight_decay=0.02, warmup_ratio=0.1, label_smoothing=0.05, regression_loss="smooth_l1", huber_beta=0.5, use_dynamic_chunking=False, chunk_target_ratio=6, chunk_encoder_layers=2, chunk_boundary_threshold=0.5, ratio_loss_alpha=0.03)

    Architecture, loss, and optimizer hyperparameters for `minSentenceClassifier`.

    Args:
        task_type (TaskType, optional): Either ``"classification"`` or
            ``"regression"``. Default: ``"classification"``.
        vocab_size (int, optional): Vocabulary size for the token embedding.
            Default: ``30522`` (Standard WordPiece, bert-base-uncased).
        num_classes (int, optional): Number of classes. Ignored when
            ``task_type == "regression"`` (uses 1 output). Default: ``2``.
        pad_token_id (int, optional): Padding token id. Default: ``0``.
        d_model (int, optional): Backbone feature dimension. Default: ``128``.
        num_layers (int, optional): Number of backbone layers. Default: ``4``.
        layer_pattern (tuple[MixerType, ...], optional): Alternating mixer
            schedule. Default: ``("livconv", "mingru")``.
        conv_kernel_size (int, optional): LIVConv kernel size. Default: ``5``.
        causal_conv (bool, optional): Whether LIVConv is causal. Default: ``False``.
        mingru_expansion (float, optional): minGRU inner dimension expansion.
            Default: ``1.5``.
        bidirectional_mingru (bool, optional): Whether minGRU is bidirectional.
            Default: ``True``.
        ffn_expansion (float, optional): SwiGLU FFN expansion factor.
            Default: ``2.67``.
        norm_eps (float, optional): RMSNorm epsilon. Default: ``1e-6``.
        dropout (float, optional): Dropout probability. Default: ``0.25``.
        pooler_num_heads (int, optional): AttentivePooler head count.
            Default: ``4``.
        head_hidden_dim (int, optional): MLP hidden dimension. Defaults to
            ``d_model`` if ``None``. Default: ``None``.
        llama_hidden_size (int, optional): Dimension of the pretrained token
            embedding (e.g. 2048 for Llama-3.2-1B). The embedding output is
            projected from this dimension to ``d_model``.
            Default: ``2048``.
        learning_rate (float, optional): Learning rate (auto-tuned via
            Tuner.lr_find). Default: ``5e-4``.
        min_lr_ratio (float, optional): Minimum LR ratio for cosine decay.
            Default: ``0.05``.
        weight_decay (float, optional): Decoupled weight decay. Default: ``0.02``.
        warmup_ratio (float, optional): Warmup fraction of total steps.
            Default: ``0.1``.
        label_smoothing (float, optional): Label smoothing for classification.
            Default: ``0.05``.
        regression_loss (RegressionLossType, optional): Regression loss type.
            Default: ``"smooth_l1"``.
        huber_beta (float, optional): SmoothL1 transition threshold.
            Default: ``0.5``.
        use_dynamic_chunking (bool, optional): If ``True``, replace the
            pretrained token embedding with byte-level input plus H-Net
            dynamic chunking (arXiv 2507.07955). Default: ``False``.
        chunk_target_ratio (int, optional): Target compression ratio
            :math:`N` for the chunking ratio loss. Default: ``6``.
        chunk_encoder_layers (int, optional): Number of LIVConv encoder
            layers applied before the chunking router. Default: ``2``.
        chunk_boundary_threshold (float, optional): Boundary probability
            threshold :math:`\tau` for ``b_t = 1\{p_t \ge \tau\}``.
            Default: ``0.5``.
        ratio_loss_alpha (float, optional): Weight :math:`\alpha` of the
            chunking ratio loss added to the task loss during training.
            Default: ``0.03`` (as fixed in the H-Net paper).
    """

    # Task & vocabulary
    task_type: TaskType = "classification"
    vocab_size: int = 30522  # Standard WordPiece (bert-base-uncased) vocabulary
    num_classes: int = 2  # Ignored when task_type == "regression" (uses 1 output)
    pad_token_id: int = 0

    # Backbone dimensions & layer schedule
    d_model: int = 128
    num_layers: int = 4
    layer_pattern: tuple[MixerType, ...] = ("livconv", "mingru")
    llama_hidden_size: int = 2048  # Llama-3.2-1B hidden size

    # LIVConv local mixer settings
    conv_kernel_size: int = 5
    causal_conv: bool = False

    # minGRU global sequence mixer settings
    mingru_expansion: float = 1.5
    bidirectional_mingru: bool = True

    # Feed-forward & Sandwich Normalization settings
    ffn_expansion: float = 2.67
    norm_eps: float = 1e-6
    dropout: float = 0.25

    # AttentivePooler -> MLP head settings
    pooler_num_heads: int = 4
    head_hidden_dim: int | None = None  # Defaults to d_model if None

    # Loss & optimizer settings (learning_rate is auto-tuned via Tuner.lr_find)
    learning_rate: float = 5e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.02
    warmup_ratio: float = 0.1
    label_smoothing: float = 0.05  # Classification only
    regression_loss: RegressionLossType = "smooth_l1"  # Regression only
    huber_beta: float = 0.5  # SmoothL1 transition threshold

    # H-Net dynamic chunking (byte-level input; arXiv 2507.07955)
    use_dynamic_chunking: bool = False
    chunk_target_ratio: int = 6
    chunk_encoder_layers: int = 2
    chunk_boundary_threshold: float = 0.5
    ratio_loss_alpha: float = 0.03


@dataclass
class TrainingConfig:
    r"""
    TrainingConfig(max_seq_len=96, batch_size=64, num_workers=2, max_epochs=15, gradient_clip_val=1.0, early_stopping_patience=4, seed=42, use_auto_lr_find=True, lr_find_min_lr=1e-6, lr_find_max_lr=1e-1, lr_find_num_steps=100)

    DataLoader, Trainer, and Lightning LR-Finder hyperparameters.

    Args:
        max_seq_len (int, optional): Maximum sequence length. Default: ``96``.
        batch_size (int, optional): DataLoader batch size. Default: ``64``.
        num_workers (int, optional): DataLoader worker count. Default: ``2``.
        max_epochs (int, optional): Maximum training epochs. Default: ``15``.
        gradient_clip_val (float, optional): Gradient clipping value.
            Default: ``1.0``.
        early_stopping_patience (int, optional): Early stopping patience.
            Default: ``4``.
        seed (int, optional): Random seed. Default: ``42``.
        use_auto_lr_find (bool, optional): Whether to run Lightning's LR finder.
            Default: ``True``.
        lr_find_min_lr (float, optional): Minimum LR for the finder.
            Default: ``1e-6``.
        lr_find_max_lr (float, optional): Maximum LR for the finder.
            Default: ``1e-1``.
        lr_find_num_steps (int, optional): Number of LR finder steps.
            Default: ``100``.
    """

    # Data & batching
    max_seq_len: int = 96
    batch_size: int = 64
    num_workers: int = 2

    # Training loop
    max_epochs: int = 15
    gradient_clip_val: float = 1.0
    early_stopping_patience: int = 4
    seed: int = 42

    # Lightning exponential LR warmup finder
    use_auto_lr_find: bool = True
    lr_find_min_lr: float = 1e-6
    lr_find_max_lr: float = 1e-1
    lr_find_num_steps: int = 100


def get_binary_sentiment_configs(
    vocab_size: int = 128256,
    pad_token_id: int = 128001,
) -> tuple[ClassifierConfig, TrainingConfig]:
    r"""
    get_binary_sentiment_configs(vocab_size=128256, pad_token_id=128001) -> (ClassifierConfig, TrainingConfig)

    Stage 1 Preset: Binary Sentiment Classification (~7.9k tweets, e.g.
    `dineshpiyasamara/sentiment-analysis-dataset`).

    Uses Llama-3.2-1B pretrained tokenizer (vocab_size=128256) and pretrained
    embedding weights.  pad_token_id defaults to Llama's eos_token_id (128001)
    since Llama has no dedicated pad token.

    Args:
        vocab_size (int, optional): Vocabulary size. Default: ``128256``
            (Llama-3.2-1B vocabulary).
        pad_token_id (int, optional): Padding token id. Default: ``128001``
            (Llama eos_token_id).

    Returns:
        tuple[ClassifierConfig, TrainingConfig]: The ``(model_config, train_config)``
        preset for binary sentiment classification.
    """
    model_config = ClassifierConfig(
        task_type="classification",
        vocab_size=vocab_size,
        num_classes=2,
        pad_token_id=pad_token_id,
        d_model=192,
        num_layers=8,
        conv_kernel_size=5,
        mingru_expansion=1.5,
        bidirectional_mingru=True,
        dropout=0.20,
        pooler_num_heads=6,
        head_hidden_dim=192,
        llama_hidden_size=2048,
        weight_decay=0.02,
        label_smoothing=0.05,
    )
    train_config = TrainingConfig(
        max_seq_len=96,
        batch_size=64,
        max_epochs=15,
        early_stopping_patience=4,
        lr_find_num_steps=100,
    )
    return model_config, train_config


def get_six_class_configs(
    vocab_size: int = 30522,
    pad_token_id: int = 0,
) -> tuple[ClassifierConfig, TrainingConfig]:
    r"""
    get_six_class_configs(vocab_size=30522, pad_token_id=0) -> (ClassifierConfig, TrainingConfig)

    Stage 2 Preset: 6-Category Sentence Classification (~16k–20k texts).
    Increases hidden width, depth, and pooler heads to separate finer class
    boundaries.

    Args:
        vocab_size (int, optional): Vocabulary size. Default: ``30522``.
        pad_token_id (int, optional): Padding token id. Default: ``0``.

    Returns:
        tuple[ClassifierConfig, TrainingConfig]: The ``(model_config, train_config)``
        preset for six-category sentence classification.
    """
    model_config = ClassifierConfig(
        task_type="classification",
        vocab_size=vocab_size,
        num_classes=6,
        pad_token_id=pad_token_id,
        d_model=192,
        num_layers=6,
        conv_kernel_size=5,
        mingru_expansion=1.5,
        bidirectional_mingru=True,
        dropout=0.25,
        pooler_num_heads=6,
        head_hidden_dim=192,
        weight_decay=0.02,
        label_smoothing=0.05,
    )
    train_config = TrainingConfig(
        max_seq_len=128,
        batch_size=64,
        max_epochs=18,
        early_stopping_patience=4,
        lr_find_num_steps=120,
    )
    return model_config, train_config


def get_humor_regression_configs(
    vocab_size: int = 30522,
    pad_token_id: int = 0,
) -> tuple[ClassifierConfig, TrainingConfig]:
    r"""
    get_humor_regression_configs(vocab_size=30522, pad_token_id=0) -> (ClassifierConfig, TrainingConfig)

    Stage 3 Preset: Humour Scoring via Continuous Regression.
    Uses wider local kernels (7) for idioms/wordplay, 8 pooler heads to pair
    setup and punchline tokens, SmoothL1Loss against rater noise, and higher
    dropout to prevent joke memorization.

    Args:
        vocab_size (int, optional): Vocabulary size. Default: ``30522``.
        pad_token_id (int, optional): Padding token id. Default: ``0``.

    Returns:
        tuple[ClassifierConfig, TrainingConfig]: The ``(model_config, train_config)``
        preset for humor scoring via continuous regression.
    """
    model_config = ClassifierConfig(
        task_type="regression",
        vocab_size=vocab_size,
        num_classes=1,
        pad_token_id=pad_token_id,
        d_model=256,
        num_layers=6,
        conv_kernel_size=7,
        mingru_expansion=1.5,
        bidirectional_mingru=True,
        dropout=0.30,
        pooler_num_heads=8,
        head_hidden_dim=256,
        weight_decay=0.03,
        regression_loss="smooth_l1",
        huber_beta=0.5,
    )
    train_config = TrainingConfig(
        max_seq_len=128,
        batch_size=64,
        max_epochs=20,
        early_stopping_patience=5,
        lr_find_num_steps=120,
    )
    return model_config, train_config


def get_binary_sentiment_hnet_ablation_configs() -> tuple[
    ClassifierConfig, TrainingConfig
]:
    r"""
    get_binary_sentiment_hnet_ablation_configs() -> (ClassifierConfig, TrainingConfig)

    Ablation preset: Binary Sentiment with a 3:2 LIVConv:minGRU block
    structure, exaggerated regularization, and byte-level H-Net dynamic
    chunking (arXiv 2507.07955) in place of the frozen Llama-3.2-1B
    embedding.

    The backbone cycles ``layer_pattern`` modulo ``num_layers``, so
    ``num_layers=10`` over ``("livconv", "livconv", "livconv", "mingru",
    "mingru")`` yields exactly two user blocks of
    ``[LivConv -> SwiGLU] x3 + [minGRU -> SwiGLU] x2``.

    Dropout, weight decay, and label smoothing are raised above the
    baseline binary-sentiment preset as a hedge against dataset-level
    overfitting.

    Returns:
        tuple[ClassifierConfig, TrainingConfig]: The ``(model_config, train_config)``
        ablation preset for binary sentiment classification.
    """
    model_config = ClassifierConfig(
        task_type="classification",
        vocab_size=257,  # UTF-8 byte ids: pad=0, byte b -> b+1
        num_classes=2,
        pad_token_id=0,
        d_model=192,
        num_layers=10,
        layer_pattern=("livconv", "livconv", "livconv", "mingru", "mingru"),
        conv_kernel_size=5,
        mingru_expansion=1.5,
        bidirectional_mingru=True,
        dropout=0.35,
        pooler_num_heads=6,
        head_hidden_dim=192,
        weight_decay=0.05,
        label_smoothing=0.10,
        use_dynamic_chunking=True,
        chunk_target_ratio=6,
        chunk_encoder_layers=2,
        chunk_boundary_threshold=0.5,
        ratio_loss_alpha=0.03,
    )
    train_config = TrainingConfig(
        max_seq_len=384,  # bytes (~4.5–5 bytes/chunk at ratio 6)
        batch_size=64,
        max_epochs=15,
        early_stopping_patience=4,
        lr_find_num_steps=100,
    )
    return model_config, train_config
