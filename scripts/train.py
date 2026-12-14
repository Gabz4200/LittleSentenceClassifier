r"""End-to-end training entry point: train minSentenceClassifier on HF Hub data.

Example:
    uv run scripts/train.py \\
        --stage binary-sentiment \\
        --dataset dineshpiyasamara/sentiment-analysis-dataset \\
        --text-column text --label-column label
"""

from __future__ import annotations

import argparse
from dataclasses import replace

from littlesentenceclassifier.config import (
    get_binary_sentiment_configs,
    get_binary_sentiment_hnet_ablation_configs,
    get_humor_regression_configs,
    get_six_class_configs,
)
from littlesentenceclassifier.data import ByteTokenizer, build_dataloaders_from_hf
from littlesentenceclassifier.training import run_training_pipeline

PRESETS: dict[str, object] = {
    "binary-sentiment": get_binary_sentiment_configs,
    "binary-sentiment-hnet": get_binary_sentiment_hnet_ablation_configs,
    "six-class": get_six_class_configs,
    "humor-regression": get_humor_regression_configs,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/train.py",
        description="Train minSentenceClassifier on a Hugging Face text dataset.",
    )
    parser.add_argument(
        "--stage",
        choices=list(PRESETS),
        default="binary-sentiment",
        help=(
            "Configuration preset (binary-sentiment / binary-sentiment-hnet / "
            "six-class / humor-regression)."
        ),
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Hugging Face dataset id, e.g. dineshpiyasamara/sentiment-analysis-dataset",
    )
    parser.add_argument(
        "--text-column",
        default=None,
        help="Text column name (inferred from common names when omitted).",
    )
    parser.add_argument(
        "--label-column",
        default=None,
        help="Label/score column name (inferred from common names when omitted).",
    )
    parser.add_argument(
        "--task",
        choices=["classification", "regression"],
        default="classification",
        help="Task type; overrides the preset when set explicitly.",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="Override max_seq_len from the preset.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch_size from the preset.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Override max_epochs from the preset.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap the number of training examples (smoke runs / fast iteration).",
    )
    parser.add_argument(
        "--tokenizer-out",
        default=None,
        help="Save the trained WordTokenizer to this JSON for later evaluation.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    build_preset = PRESETS[args.stage]
    model_config, train_config = build_preset()

    if args.task:
        model_config = replace(model_config, task_type=args.task)  # type: ignore[arg-type]

    overrides: dict[str, object] = {}
    if args.max_seq_len is not None:
        overrides["max_seq_len"] = args.max_seq_len
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.max_epochs is not None:
        overrides["max_epochs"] = args.max_epochs
    if overrides:
        train_config = replace(train_config, **overrides)

    # Byte-level H-Net ablation uses a fixed ByteTokenizer; the Llama stages
    # load the pretrained Llama tokenizer instead.
    use_bytes = model_config.use_dynamic_chunking
    data = build_dataloaders_from_hf(
        args.dataset,
        tokenizer=ByteTokenizer() if use_bytes else None,
        task_type=args.task,
        text_column=args.text_column,
        label_column=args.label_column,
        max_seq_len=train_config.max_seq_len,
        batch_size=train_config.batch_size,
        num_workers=train_config.num_workers,
        seed=train_config.seed,
        max_samples=args.max_samples,
        vocab_size=model_config.vocab_size,
        pretrained_tokenizer=(None if use_bytes else "meta-llama/Llama-3.2-1B"),
    )

    # Align the model config with the actual dataset/tokenizer before training.
    model_config = replace(
        model_config,
        pad_token_id=data["tokenizer"].pad_token_id,
        num_classes=data["num_classes"] if args.task == "classification" else 1,
    )

    if args.tokenizer_out is not None:
        data["tokenizer"].save_json(args.tokenizer_out)
        print(f"[Tokenizer] Saved to {args.tokenizer_out}")

    run_training_pipeline(
        train_loader=data["train_loader"],
        val_loader=data["val_loader"],
        test_loader=data["test_loader"],
        model_config=model_config,
        train_config=train_config,
    )
    print("[Train] Finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
