r"""Evaluation entry point: score a minSentenceClassifier checkpoint on HF Hub data.

Example:
    uv run scripts/eval.py \\
        --checkpoint minSentenceClassifier-epoch=01-val_loss=0.123-val_acc=0.900.ckpt \\
        --dataset dineshpiyasamara/sentiment-analysis-dataset \\
        --tokenizer-json tokenizer.json --predictions-out predictions.csv
"""

from __future__ import annotations

import argparse
import csv

import lightning as L

from littlesentenceclassifier.data import WordTokenizer, build_dataloaders_from_hf
from littlesentenceclassifier.models import minSentenceClassifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/eval.py",
        description="Evaluate a minSentenceClassifier checkpoint on a Hugging Face dataset.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Model checkpoint (.ckpt) to evaluate.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Hugging Face dataset id.",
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
        help="Task type of the checkpoint.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Evaluation batch size.",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=96,
        help="Max sequence length used at tokenization time.",
    )
    parser.add_argument(
        "--tokenizer-json",
        default=None,
        help="Saved WordTokenizer JSON (produced by scripts/train.py --tokenizer-out).",
    )
    parser.add_argument(
        "--predictions-out",
        default=None,
        help="Optional CSV path to write per-example predictions.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    data = build_dataloaders_from_hf(
        args.dataset,
        task_type=args.task,
        text_column=args.text_column,
        label_column=args.label_column,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
    )

    if args.tokenizer_json is not None:
        tokenizer = WordTokenizer.load_json(args.tokenizer_json)
        if tokenizer.pad_token_id != data["tokenizer"].pad_token_id:
            raise ValueError(
                "Tokenizer pad_token_id mismatch between saved tokenizer and dataset"
            )
    else:
        tokenizer = data["tokenizer"]

    model = minSentenceClassifier.load_from_checkpoint(args.checkpoint)
    trainer = L.Trainer(
        accelerator="auto",
        devices="auto",
        logger=False,
        enable_checkpointing=False,
    )

    eval_loader = (
        data["test_loader"] if data["test_loader"] is not None else data["val_loader"]
    )
    if eval_loader is None:
        raise ValueError("Dataset has no validation or test split to evaluate on.")

    metrics = trainer.test(model, dataloaders=eval_loader, ckpt_path=None)
    print(f"[Eval] Checkpoint: {args.checkpoint}")
    print(f"[Eval] Test metrics: {metrics}")

    if args.predictions_out is not None:
        raw_predictions = trainer.predict(model, dataloaders=eval_loader)
        with open(args.predictions_out, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["prediction"])
            for batch_predictions in raw_predictions:
                if model.config.task_type == "regression":
                    values = batch_predictions["scores"].tolist()
                else:
                    values = batch_predictions["preds"].tolist()
                for value in values:
                    writer.writerow([value])
        print(f"[Eval] Predictions written to {args.predictions_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
