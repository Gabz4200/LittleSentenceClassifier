r"""
`minSentenceClassifier`: the PyTorch Lightning module for sentence
classification & regression.

Architecture:
    input_ids -> Token Embedding + Dropout
        -> N x HybridBackboneBlock (components.backbone)
        -> Final RMSNorm
        -> AttentivePooler (head) -> PredictionMLP (head)
            -> class logits (classification) or scalar score (regression)
"""

from dataclasses import asdict
from typing import Any, Literal

import lightning as L
import torch
import torch.nn.functional as F
from torch import nn

from ..config import ClassifierConfig
from .components import DynamicChunker, HybridBackboneBlock
from .head import AttentivePooler, PredictionMLP


class minSentenceClassifier(L.LightningModule):
    r"""
    minSentenceClassifier(config=None, learning_rate=None, **kwargs)

    PyTorch Lightning sentence model combining a hybrid LIVConv + minGRU
    backbone with LFM3 Sandwich Normalization and an
    :class:`~littlesentenceclassifier.models.head.AttentivePooler` ->
    :class:`~littlesentenceclassifier.models.head.PredictionMLP` head.

    Supports both multi-class classification and continuous regression, and
    exposes ``self.learning_rate`` directly for Lightning's
    :meth:`~lightning.pytorch.tuner.Tuner.lr_find`.

    Architecture:

        input_ids -> Token Embedding + Dropout
            -> N x :class:`~littlesentenceclassifier.models.components.backbone.HybridBackboneBlock`
            -> Final :class:`torch.nn.RMSNorm`
            -> :class:`~littlesentenceclassifier.models.head.AttentivePooler`
            -> :class:`~littlesentenceclassifier.models.head.PredictionMLP`
                -> class logits (classification) or scalar score (regression)

    Args:
        config (ClassifierConfig | dict[str, Any] | None, optional): Model
            configuration. If ``None``, a default :class:`ClassifierConfig` is
            built from ``kwargs``. If a dict, it is converted to a
            :class:`ClassifierConfig`. Default: ``None``.
        learning_rate (float, optional): Explicit learning rate. If ``None``,
            ``config.learning_rate`` is used. This attribute is required by
            Lightning's :meth:`~lightning.pytorch.tuner.Tuner.lr_find`.
            Default: ``None``.
        **kwargs: Additional keyword arguments forwarded to
            :class:`ClassifierConfig` when ``config`` is ``None``.

    Raises:
        ValueError: If the configuration produced by ``config`` or ``kwargs``
            is invalid.

    .. note::
        ``self.learning_rate`` is kept in sync with ``config.learning_rate`` so
        the Lightning :class:`~lightning.pytorch.tuner.Tuner` can override it
        during LR finding.

    Examples::
        >>> from littlesentenceclassifier.config import ClassifierConfig
        >>> from littlesentenceclassifier.models import minSentenceClassifier
        >>> import torch
        >>> config = ClassifierConfig(d_model=16, num_layers=1, vocab_size=50)
        >>> model = minSentenceClassifier(config)
        >>> input_ids = torch.randint(1, 50, (2, 9))
        >>> with torch.no_grad():
        ...     logits = model(input_ids)
        >>> logits.shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        config: ClassifierConfig | dict[str, Any] | None = None,
        learning_rate: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        # Supports instantiation via minSentenceClassifier(config) as well as
        # minSentenceClassifier.load_from_checkpoint("path/to/checkpoint.ckpt")
        if config is None:
            config = ClassifierConfig(**kwargs)
        elif isinstance(config, dict):
            config = ClassifierConfig(**config)

        # Explicit `self.learning_rate` attribute required by Tuner.lr_find
        self.learning_rate: float = (
            learning_rate if learning_rate is not None else config.learning_rate
        )
        config.learning_rate = self.learning_rate
        self.config = config

        self.save_hyperparameters(
            {**asdict(config), "learning_rate": self.learning_rate}
        )

        head_hidden_dim = config.head_hidden_dim or config.d_model
        output_dim = 1 if config.task_type == "regression" else config.num_classes

        # Embedding layer: uses pretrained Llama-3.2-1B weights when
        # config.vocab_size == 128256, else trains from scratch. Byte-level
        # H-Net mode embeds directly at d_model (no projection needed).
        if config.use_dynamic_chunking:
            self.token_embedding = nn.Embedding(
                num_embeddings=config.vocab_size,
                embedding_dim=config.d_model,
                padding_idx=config.pad_token_id,
            )
            self.embed_proj: nn.Module = nn.Identity()
        else:
            self.token_embedding = nn.Embedding(
                num_embeddings=config.vocab_size,
                embedding_dim=config.llama_hidden_size,
                padding_idx=config.pad_token_id,
            )
            # Project pretrained embedding (llama_hidden_size) down to d_model.
            self.embed_proj = nn.Linear(config.llama_hidden_size, config.d_model)
        self.embed_dropout = nn.Dropout(config.dropout)

        # Alternating hybrid backbone blocks
        pattern_len = len(config.layer_pattern)
        self.blocks = nn.ModuleList(
            [
                HybridBackboneBlock(
                    config=config,
                    mixer_type=config.layer_pattern[layer_idx % pattern_len],
                )
                for layer_idx in range(config.num_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(config.d_model, eps=config.norm_eps)

        # H-Net dynamic chunking (byte-level mode only): encoder + router at
        # byte resolution; the main blocks above run at chunk resolution.
        self.chunker = DynamicChunker(config) if config.use_dynamic_chunking else None
        # Filled by forward() in chunking mode; consumed by _shared_step().
        self._last_ratio_loss: torch.Tensor | None = None

        # Head: AttentivePooler -> MLP
        self.pooler = AttentivePooler(
            d_model=config.d_model,
            num_heads=config.pooler_num_heads,
            norm_eps=config.norm_eps,
            dropout=config.dropout,
        )
        self.head_mlp = PredictionMLP(
            d_model=config.d_model,
            hidden_dim=head_hidden_dim,
            output_dim=output_dim,
            dropout=config.dropout,
        )

        self.apply(self._init_weights)

        # Load pretrained Llama-3.2-1B embeddings AFTER init so they are not
        # overwritten by random re-initialization. Frozen and quantized to
        # float16 to control RAM usage on the 8 GB laptop.
        self._load_pretrained_embeddings(config)

    def _init_weights(self, module: nn.Module) -> None:
        r"""
        _init_weights(module) -> None

        Initialize module weights: Normal(0, 0.02) for Linear/Embedding/Conv1d
        weights, zero biases, and zero the Embedding padding row.

        Args:
            module (torch.nn.Module): The module whose parameters to initialize.
        """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _load_pretrained_embeddings(self, config: ClassifierConfig) -> None:
        r"""
        _load_pretrained_embeddings(config) -> None

        Load pretrained Llama-3.2-1B token embedding weights into
        ``self.token_embedding`` when ``config.vocab_size == 128256``
        (Llama-3.2-1B vocabulary size).  Weights are read from the
        ``model.safetensors`` file on Hugging Face Hub
        (``meta-llama/Llama-3.2-1B``), key ``model.embed_tokens.weight``.

        Embedding rows that fall outside the pretrained vocabulary (should not
        happen for 128256) are left at their random initialization.  The
        padding row (``config.pad_token_id``) is zeroed to match the existing
        convention.

        Args:
            config (ClassifierConfig): Model configuration.
        """
        if config.vocab_size != 128256:
            return

        try:
            from huggingface_hub import hf_hub_download
            from safetensors import safe_open

            safetensors_path = hf_hub_download(
                "meta-llama/Llama-3.2-1B", "model.safetensors"
            )
            with safe_open(safetensors_path, framework="pt", device="cpu") as f:
                embed_weight = f.get_slice("model.embed_tokens.weight")
                weight = embed_weight[: config.vocab_size, :].to(
                    dtype=self.token_embedding.weight.dtype
                )
                with torch.no_grad():
                    self.token_embedding.weight.copy_(weight)
                # Zero the padding row.
                with torch.no_grad():
                    self.token_embedding.weight[config.pad_token_id].zero_()
            # Freeze pretrained embedding: only projection + backbone + head train.
            # This keeps memory controlled (~10M trainable params vs ~267M total).
            self.token_embedding.weight.requires_grad = False
            # Quantize frozen embeddings to float16: ~524 MB instead of ~1.05 GB
            # for the 128256 x 2048 table. Frozen weights don't need full precision.
            self.token_embedding.weight.data = self.token_embedding.weight.data.to(
                torch.float16
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load pretrained Llama-3.2-1B embeddings. "
                "Ensure you are logged into Hugging Face Hub "
                "(`huggingface-cli login`) and have network access."
            ) from exc

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""
        forward(input_ids, attention_mask=None) -> Tensor

        Run the full model forward pass.

        In dynamic-chunking mode (``config.use_dynamic_chunking``), byte
        embeddings are encoded and routed into chunks, the backbone runs at
        chunk resolution, and the result is dechunked back to byte resolution
        before pooling; ``self._last_ratio_loss`` is refreshed as a side
        effect for :meth:`_shared_step`.

        Args:
            input_ids (Tensor): Token indices of shape
                :math:`(\text{batch\_size}, \text{seq\_len})`.
            attention_mask (Tensor, optional): Binary mask of shape
                :math:`(\text{batch\_size}, \text{seq\_len})` with ``1`` for real
                tokens and ``0`` for padding. If ``None``, inferred from
                ``config.pad_token_id``. Default: ``None``.

        Returns:
            Tensor: Classification logits of shape
            :math:`(\text{batch\_size}, \text{num\_classes})`, or regression
            scores of shape :math:`(\text{batch\_size},)` when
            ``task_type == "regression"``.
        """
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).long()

        if self.config.use_dynamic_chunking:
            if self.chunker is None:
                raise RuntimeError(
                    "use_dynamic_chunking is True but no DynamicChunker was built."
                )
            # Byte-level H-Net path: encoder + router at byte resolution,
            # backbone at chunk resolution, then dechunk back to bytes.
            encoder_states = self.chunker.encode(
                self.embed_dropout(self.token_embedding(input_ids)),
                attention_mask=attention_mask,
            )
            p, b = self.chunker.route(encoder_states, attention_mask)
            chunks, chunk_mask, p_c = self.chunker.downsample(encoder_states, b, p)
            self._last_ratio_loss = self.chunker.ratio_loss(
                b, p, attention_mask, self.config.chunk_target_ratio
            )
            hidden_states = chunks
            backbone_mask = chunk_mask
        else:
            hidden_states = self.embed_dropout(
                self.embed_proj(
                    self.token_embedding(input_ids).to(self.embed_proj.weight.dtype)
                )
            )
            backbone_mask = attention_mask

        for block in self.blocks:
            hidden_states = block(hidden_states, attention_mask=backbone_mask)

        hidden_states = self.final_norm(hidden_states)

        if self.config.use_dynamic_chunking:
            hidden_states = self.chunker.dechunk(
                hidden_states,
                p_c,
                b,
                p,
                encoder_states,
                attention_mask,
            )

        pooled_cls = self.pooler(hidden_states, attention_mask=attention_mask)
        raw_output = self.head_mlp(pooled_cls)

        if self.config.task_type == "regression":
            return raw_output.squeeze(-1)  # -> (batch_size,)
        return raw_output  # -> (batch_size, num_classes)

    def _unpack_batch(
        self, batch: dict[str, torch.Tensor] | tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        r"""
        _unpack_batch(batch) -> (input_ids, attention_mask, labels)

        Unpack a batch into ``(input_ids, attention_mask, labels)``.

        Supports both dictionary batches (Hugging Face style) and tuple batches.

        Args:
            batch (dict[str, Tensor] | tuple[Tensor, ...]): A dictionary batch
                with ``input_ids``, optional ``attention_mask``, and ``labels``,
                or a 2- or 3-element tuple ``(input_ids, [attention_mask], labels)``.

        Returns:
            tuple[Tensor, Tensor | None, Tensor | None]: The unpacked
            ``input_ids``, ``attention_mask`` (may be ``None``), and ``labels``
            (may be ``None``).

        Raises:
            ValueError: If ``batch`` is neither a dict nor a 2-/3-element tuple.
        """
        if isinstance(batch, dict):
            input_ids = batch["input_ids"]
            attention_mask = batch.get("attention_mask")
            labels = batch.get("labels", batch.get("label", batch.get("score")))
            return input_ids, attention_mask, labels

        if len(batch) == 3:
            return batch[0], batch[1], batch[2]
        if len(batch) == 2:
            return batch[0], None, batch[1]

        raise ValueError(
            f"Expected batch as dict or 2-/3-element tuple, got length {len(batch)}."
        )

    def _compute_regression_loss(
        self, predictions: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        r"""
        _compute_regression_loss(predictions, targets) -> Tensor

        Compute the regression loss: SmoothL1 or MSE per the config.

        Args:
            predictions (Tensor): Predicted scores of shape
                :math:`(\text{batch\_size},)` or
                :math:`(\text{batch\_size}, 1)`.
            targets (Tensor): Ground-truth targets of the same shape.

        Returns:
            Tensor: Scalar regression loss.
        """
        if self.config.regression_loss == "mse":
            return F.mse_loss(predictions, targets)
        return F.smooth_l1_loss(predictions, targets, beta=self.config.huber_beta)

    def _shared_step(
        self,
        batch: dict[str, torch.Tensor] | tuple[torch.Tensor, ...],
        stage: Literal["train", "val", "test"],
    ) -> torch.Tensor:
        r"""
        _shared_step(batch, stage) -> Tensor

        Shared forward + loss + metric logic for train/val/test steps.

        Args:
            batch (dict[str, Tensor] | tuple[Tensor, ...]): A dictionary batch
                with ``input_ids``, optional ``attention_mask``, and ``labels``,
                or a 2- or 3-element tuple.
            stage (Literal["train", "val", "test"]): The current stage.

        Returns:
            Tensor: The scalar loss for the step.

        Raises:
            ValueError: If the batch is missing target labels.
        """
        input_ids, attention_mask, labels = self._unpack_batch(batch)
        if labels is None:
            raise ValueError(f"Batch in {stage}_step is missing target labels.")

        outputs = self(input_ids, attention_mask=attention_mask)
        batch_size = input_ids.size(0)

        if self.config.task_type == "classification":
            targets = labels.long()
            loss = F.cross_entropy(
                outputs,
                targets,
                label_smoothing=self.config.label_smoothing
                if stage == "train"
                else 0.0,
            )
            accuracy = (outputs.argmax(dim=-1) == targets).float().mean()
            self.log(
                f"{stage}_acc",
                accuracy,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
                batch_size=batch_size,
            )
        else:
            targets = labels.float().view_as(outputs)
            loss = self._compute_regression_loss(outputs, targets)
            mae = F.l1_loss(outputs, targets)
            rmse = torch.sqrt(F.mse_loss(outputs, targets))
            self.log(
                f"{stage}_mae",
                mae,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
                batch_size=batch_size,
            )
            self.log(
                f"{stage}_rmse",
                rmse,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
                batch_size=batch_size,
            )

        if self.config.use_dynamic_chunking and self._last_ratio_loss is not None:
            ratio_loss = self._last_ratio_loss
            self.log(
                f"{stage}_ratio_loss",
                ratio_loss,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
                batch_size=batch_size,
            )
            if stage == "train":
                # H-Net objective: L = L_task + alpha * L_ratio (train only).
                loss = loss + self.config.ratio_loss_alpha * ratio_loss

        self.log(
            f"{stage}_loss",
            loss,
            on_step=(stage == "train"),
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        return loss

    def training_step(
        self,
        batch: dict[str, torch.Tensor] | tuple[torch.Tensor, ...],
        batch_idx: int,
    ) -> torch.Tensor:
        r"""
        training_step(batch, batch_idx) -> Tensor

        Compute the training loss for a batch and log metrics.

        Args:
            batch (dict[str, Tensor] | tuple[Tensor, ...]): A dictionary batch
                with ``input_ids``, optional ``attention_mask``, and ``labels``,
                or a 2- or 3-element tuple ``(input_ids, [attention_mask], labels)``.
            batch_idx (int): Index of the current batch.

        Returns:
            Tensor: The scalar training loss.
        """
        return self._shared_step(batch, stage="train")

    def validation_step(
        self,
        batch: dict[str, torch.Tensor] | tuple[torch.Tensor, ...],
        batch_idx: int,
    ) -> torch.Tensor:
        r"""
        validation_step(batch, batch_idx) -> Tensor

        Compute the validation loss for a batch and log metrics.

        Args:
            batch (dict[str, Tensor] | tuple[Tensor, ...]): A dictionary batch
                with ``input_ids``, optional ``attention_mask``, and ``labels``,
                or a 2- or 3-element tuple ``(input_ids, [attention_mask], labels)``.
            batch_idx (int): Index of the current batch.

        Returns:
            Tensor: The scalar validation loss.
        """
        return self._shared_step(batch, stage="val")

    def test_step(
        self,
        batch: dict[str, torch.Tensor] | tuple[torch.Tensor, ...],
        batch_idx: int,
    ) -> torch.Tensor:
        r"""
        test_step(batch, batch_idx) -> Tensor

        Compute the test loss for a batch and log metrics.

        Args:
            batch (dict[str, Tensor] | tuple[Tensor, ...]): A dictionary batch
                with ``input_ids``, optional ``attention_mask``, and ``labels``,
                or a 2- or 3-element tuple ``(input_ids, [attention_mask], labels)``.
            batch_idx (int): Index of the current batch.

        Returns:
            Tensor: The scalar test loss.
        """
        return self._shared_step(batch, stage="test")

    def predict_step(
        self,
        batch: dict[str, torch.Tensor] | tuple[torch.Tensor, ...],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> dict[str, torch.Tensor]:
        r"""
        predict_step(batch, batch_idx, dataloader_idx=0) -> dict[str, Tensor]

        Produce predictions for a batch.

        Args:
            batch (dict[str, Tensor] | tuple[Tensor, ...]): A dictionary batch
                with ``input_ids`` and optional ``attention_mask``, or a tuple
                ``(input_ids, [attention_mask])``.
            batch_idx (int): Index of the current batch.
            dataloader_idx (int, optional): Index of the dataloader.
                Default: ``0``.

        Returns:
            dict[str, Tensor]: For classification: ``{"logits", "probs", "preds"}``.
                For regression: ``{"scores"}``.
        """
        if isinstance(batch, dict):
            input_ids = batch["input_ids"]
            attention_mask = batch.get("attention_mask")
        elif isinstance(batch, (tuple, list)):
            input_ids = batch[0]
            attention_mask = (
                batch[1]
                if len(batch) > 1
                and isinstance(batch[1], torch.Tensor)
                and batch[1].ndim == 2
                else None
            )
        else:
            input_ids = batch
            attention_mask = None

        outputs = self(input_ids, attention_mask=attention_mask)

        if self.config.task_type == "regression":
            return {"scores": outputs}

        probs = F.softmax(outputs, dim=-1)
        return {"logits": outputs, "probs": probs, "preds": probs.argmax(dim=-1)}

    def configure_optimizers(self):
        r"""
        configure_optimizers() -> Optimizer | dict[str, Any]

        Build the AdamW optimizer with decoupled weight decay and an optional
        warmup + cosine LR schedule.

        Decoupled weight decay: decay 2D+ linear/conv weights only; never decay
        1D RMSNorm scales, biases, token embeddings, or the learned
        [CLS] query.

        During Lightning's :meth:`~lightning.pytorch.tuner.Tuner.lr_find`
        tuning stage, returns the bare optimizer so no external scheduler
        interferes with the exponential LR warmup sweep.

        Returns:
            Optimizer | dict[str, Any]: The AdamW optimizer, or a dict with
            ``"optimizer"`` and ``"lr_scheduler"`` when not tuning.
        """
        # Keep config synced if Tuner.lr_find updated self.learning_rate
        self.config.learning_rate = self.learning_rate

        # Decoupled weight decay: decay 2D+ linear/conv weights only; never decay
        # 1D RMSNorm scales, biases, token embeddings, or the learned [CLS] query
        decay_params: list[nn.Parameter] = []
        no_decay_params: list[nn.Parameter] = []

        for param_name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if (
                param.ndim < 2
                or "norm" in param_name
                or "token_embedding" in param_name
                or "cls_query" in param_name
            ):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": self.config.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=self.learning_rate,
            betas=(0.9, 0.95),
        )

        # Return bare optimizer during Tuner.lr_find so no external scheduler
        # interferes with Lightning's exponential LR warmup sweep
        is_tuning = (
            self._trainer is not None
            and getattr(self.trainer.state, "stage", None) == "tune"
        )
        if self._trainer is None or is_tuning:
            return optimizer

        total_steps = int(self.trainer.estimated_stepping_batches)
        if total_steps <= 0:
            return optimizer

        warmup_steps = max(1, int(total_steps * self.config.warmup_ratio))
        decay_steps = max(1, total_steps - warmup_steps)

        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=decay_steps,
            eta_min=self.learning_rate * self.config.min_lr_ratio,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
