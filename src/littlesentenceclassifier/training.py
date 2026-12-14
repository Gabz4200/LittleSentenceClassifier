r"""
Training pipeline: Lightning Trainer with automatic LR finding via `Tuner.lr_find`.
"""

import lightning as L
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.tuner import Tuner
from torch.utils.data import DataLoader

from .config import ClassifierConfig, TrainingConfig
from .models import minSentenceClassifier


def run_training_pipeline(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader | None = None,
    model_config: ClassifierConfig | None = None,
    train_config: TrainingConfig | None = None,
) -> minSentenceClassifier:
    r"""
    run_training_pipeline(train_loader, val_loader, test_loader=None, model_config=None, train_config=None) -> minSentenceClassifier

    Run Lightning's exponential LR warmup finder (:meth:`~lightning.pytorch.tuner.Tuner.lr_find`)
    to pick the optimal learning rate, then train and evaluate
    `minSentenceClassifier`.

    Args:
        train_loader (DataLoader): Training DataLoader.
        val_loader (DataLoader): Validation DataLoader.
        test_loader (DataLoader, optional): Test DataLoader. If ``None``, no
            test evaluation is run. Default: ``None``.
        model_config (ClassifierConfig, optional): Model configuration. If
            ``None``, a default :class:`ClassifierConfig` is used.
            Default: ``None``.
        train_config (TrainingConfig, optional): Training configuration. If
            ``None``, a default :class:`TrainingConfig` is used.
            Default: ``None``.

    Returns:
        minSentenceClassifier: The trained model.

    Side effects:
        Prints the LR finder suggestion and active learning rate (intentional
        CLI/Tuner progress output).
    """
    model_config = model_config or ClassifierConfig()
    train_config = train_config or TrainingConfig()

    L.seed_everything(train_config.seed, workers=True)
    model = minSentenceClassifier(model_config)

    metric_tag = "val_acc" if model_config.task_type == "classification" else "val_mae"
    callbacks = [
        ModelCheckpoint(
            monitor="val_loss",
            mode="min",
            save_top_k=1,
            filename=f"minSentenceClassifier-{{epoch:02d}}-{{val_loss:.3f}}-{{{metric_tag}:.3f}}",
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=train_config.early_stopping_patience,
            mode="min",
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    trainer = L.Trainer(
        max_epochs=train_config.max_epochs,
        accelerator="auto",
        devices="auto",
        gradient_clip_val=train_config.gradient_clip_val,
        callbacks=callbacks,
        log_every_n_steps=10,
    )

    if train_config.use_auto_lr_find:
        tuner = Tuner(trainer)
        lr_finder = tuner.lr_find(
            model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            min_lr=train_config.lr_find_min_lr,
            max_lr=train_config.lr_find_max_lr,
            num_training=train_config.lr_find_num_steps,
            mode="exponential",
            early_stop_threshold=4.0,
            update_attr=True,
        )
        suggested_lr = lr_finder.suggestion()
        if suggested_lr is not None:
            print(f"[Tuner.lr_find] Suggested LR: {suggested_lr:.2e}")
        else:
            print(
                "[Tuner.lr_find] No suggestion (lr_find stopped early); keeping configured LR"
            )
        print(f"[Tuner.lr_find] Active model.learning_rate: {model.learning_rate:.2e}")

    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    if test_loader is not None:
        trainer.test(model, dataloaders=test_loader, ckpt_path="best")

    return model
