r"""
Console-script entry point and multi-stage smoke tests for `minSentenceClassifier`.

`main()` is the target of the `littlesentenceclassifier` console script declared
in `pyproject.toml`.
"""

from functools import partial

import torch
from torch.utils.data import DataLoader

from .config import (
    ClassifierConfig,
    get_binary_sentiment_configs,
    get_humor_regression_configs,
    get_six_class_configs,
)
from .data import TokenizedSequenceDataset, collate_padded_batch
from .training import run_training_pipeline


def verify_padding_invariance(config: ClassifierConfig) -> None:
    r"""
    verify_padding_invariance(config) -> None

    Confirm that padded positions have zero effect on forward outputs.

    Args:
        config (ClassifierConfig): The model configuration to verify against.
    """
    from .models import minSentenceClassifier

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = minSentenceClassifier(config).to(device)
    model.eval()

    input_ids = torch.randint(1, config.vocab_size, (2, 12), device=device)
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        device=device,
    )

    with torch.no_grad():
        outputs_clean = model(input_ids, attention_mask=attention_mask)
        corrupted_ids = input_ids.clone()
        corrupted_ids[0, 7:] = 999
        corrupted_ids[1, 4:] = 1234
        outputs_corrupted = model(corrupted_ids, attention_mask=attention_mask)

    max_diff = (outputs_clean - outputs_corrupted).abs().max().item()
    print(f"[Verification] Max padding invariance error: {max_diff:.2e}")
    assert max_diff < 1e-5, f"Padding leaked into outputs (diff={max_diff})"


def run_smoke_tests() -> None:
    r"""
    run_smoke_tests() -> None

    Exercise every stage preset with synthetic variable-length data.
    """
    presets = {
        "stage_1_binary_sentiment": get_binary_sentiment_configs(),
        "stage_2_six_class_categories": get_six_class_configs(),
        "stage_3_humor_regression": get_humor_regression_configs(),
    }

    for stage_name, (m_cfg, t_cfg) in presets.items():
        print(f"\n=== Testing {stage_name} ({m_cfg.task_type}) ===")
        verify_padding_invariance(m_cfg)

        # Variable-length synthetic sequences to exercise dynamic padding + LR finder
        num_samples = 128
        synthetic_sequences = [
            torch.randint(
                1, m_cfg.vocab_size, (int(torch.randint(6, 40, (1,)).item()),)
            )
            for _ in range(num_samples)
        ]

        if m_cfg.task_type == "classification":
            synthetic_targets = torch.randint(0, m_cfg.num_classes, (num_samples,))
            target_dtype = torch.long
        else:
            synthetic_targets = torch.rand(num_samples) * 5.0
            target_dtype = torch.float32

        dataset = TokenizedSequenceDataset(
            tokenized_sequences=synthetic_sequences,
            targets=synthetic_targets,
            max_seq_len=t_cfg.max_seq_len,
            target_dtype=target_dtype,
        )
        collate_fn = partial(collate_padded_batch, pad_token_id=m_cfg.pad_token_id)

        train_loader = DataLoader(
            dataset,
            batch_size=t_cfg.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            dataset,
            batch_size=t_cfg.batch_size,
            collate_fn=collate_fn,
        )

        # Shorten epochs/steps strictly for fast smoke testing
        t_cfg.max_epochs = 1
        t_cfg.lr_find_num_steps = 10

        run_training_pipeline(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=val_loader,
            model_config=m_cfg,
            train_config=t_cfg,
        )


def main() -> None:
    r"""
    main() -> None

    Entry point for the `littlesentenceclassifier` console script.
    """
    run_smoke_tests()


if __name__ == "__main__":
    main()
