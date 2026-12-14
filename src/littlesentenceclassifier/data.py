r"""
Dataset, tokenization, and Hugging Face Hub wiring for `minSentenceClassifier`.

`build_dataloaders_from_hf` loads a text dataset from the Hugging Face Hub,
infers its text/label columns, trains a `WordTokenizer` on the training split,
and returns PyTorch `DataLoader`s ready for `run_training_pipeline`.
"""

import json
import re
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset, DatasetDict, load_dataset
from torch.utils.data import DataLoader

from .config import TaskType

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<|unk|>"

# Word/punctuation tokenizer: runs of word characters or single non-space chars.
WORD_RE = re.compile(r"\w+|[^\w\s]")

TEXT_COLUMN_CANDIDATES = ("text", "sentence", "review", "comment", "body", "content")
LABEL_COLUMN_CANDIDATES = (
    "label",
    "labels",
    "sentiment",
    "class",
    "target",
    "score",
    "rating",
)

# Default pretrained tokenizer used when no tokenizer is supplied.
DEFAULT_LLAMA_MODEL = "meta-llama/Llama-3.2-1B"


def _first_match(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    r"""
    _first_match(columns, candidates) -> str | None

    Return the first dataset column matching one of the candidate names.

    Args:
        columns (list[str]): Dataset column names.
        candidates (tuple[str, ...]): Candidate column names to match, in
            priority order.

    Returns:
        str | None: The first matching column name, or ``None`` if none match.
    """
    lowered = {column.lower(): column for column in columns}
    for name in candidates:
        if name in lowered:
            return lowered[name]
    return None


def _resolve_splits(
    raw: Dataset | DatasetDict,
    train_split: str,
    val_split: str | None,
    test_split: str | None,
    seed: int,
) -> tuple[Dataset, Dataset | None, Dataset | None]:
    r"""
    _resolve_splits(raw, train_split, val_split, test_split, seed) -> (train, val, test)

    Resolve train/validation/test splits, carving them deterministically when
    missing.

    Args:
        raw (Dataset | DatasetDict): The raw dataset or dataset dictionary.
        train_split (str): Name of the train split.
        val_split (str | None): Name of the validation split, or ``None``.
        test_split (str | None): Name of the test split, or ``None``.
        seed (int): Deterministic split seed.

    Returns:
        tuple[Dataset, Dataset | None, Dataset | None]: The resolved
        ``(train_raw, val_raw, test_raw)`` splits.
    """
    if isinstance(raw, DatasetDict):
        if train_split in raw:
            train_raw = raw[train_split]
        else:
            train_raw = next(iter(raw.values()))

        def get(split: str | None) -> Dataset | None:
            return raw[split] if split is not None and split in raw else None
    else:
        train_raw = raw

        def get(split: str | None) -> Dataset | None:
            return None

    val_raw = get(val_split)
    test_raw = get(test_split)

    if val_raw is None and test_raw is None:
        train_val_test = train_raw.train_test_split(test_size=0.2, seed=seed)
        train_raw, test_raw = train_val_test["train"], train_val_test["test"]
        train_val = train_raw.train_test_split(test_size=0.125, seed=seed)
        train_raw, val_raw = train_val["train"], train_val["test"]
    elif val_raw is None:
        train_val = train_raw.train_test_split(test_size=0.1, seed=seed)
        train_raw, val_raw = train_val["train"], train_val["test"]
    elif test_raw is None:
        train_test = train_raw.train_test_split(test_size=0.1, seed=seed)
        train_raw, test_raw = train_test["train"], train_test["test"]

    return train_raw, val_raw, test_raw


class WordTokenizer:
    r"""
    WordTokenizer(vocab, pad_token="<pad>", unk_token="<|unk|>")

    Deterministic word-level tokenizer with a frequency-capped vocabulary.

    ``<pad>`` is always id 0 (safe for :class:`torch.nn.Embedding` with
    ``padding_idx=0`` and the collate padding value); ``<|unk|>`` is id 1.
    """

    def __init__(
        self,
        vocab: dict[str, int],
        pad_token: str = PAD_TOKEN,
        unk_token: str = UNK_TOKEN,
    ) -> None:
        if pad_token not in vocab:
            raise ValueError(f"pad_token {pad_token!r} missing from vocab")
        if unk_token not in vocab:
            raise ValueError(f"unk_token {unk_token!r} missing from vocab")
        self._vocab = dict(vocab)
        self.pad_token = pad_token
        self.unk_token = unk_token

    @property
    def pad_token_id(self) -> int:
        r"""int: The vocabulary id of the padding token (always ``0``)."""
        return self._vocab[self.pad_token]

    @property
    def unk_token_id(self) -> int:
        r"""int: The vocabulary id of the unknown token (always ``1``)."""
        return self._vocab[self.unk_token]

    def __len__(self) -> int:
        return len(self._vocab)

    @classmethod
    def train_from_texts(
        cls,
        texts: list[str],
        *,
        vocab_size: int | None = None,
        min_freq: int = 1,
    ) -> "WordTokenizer":
        r"""
        train_from_texts(texts, *, vocab_size=None, min_freq=1) -> WordTokenizer

        Train a tokenizer from a list of texts, building a frequency-capped
        vocabulary.

        Args:
            texts (list[str]): Texts to build the vocabulary from.
            vocab_size (int, optional): Maximum vocabulary size including the
                two reserved tokens. If ``None``, no cap is applied.
                Default: ``None``.
            min_freq (int, optional): Minimum frequency for a word to be
                included. Default: ``1``.

        Returns:
            WordTokenizer: A tokenizer with a deterministic vocabulary ordered
            by descending frequency, then alphabetically.
        """
        frequencies: Counter[str] = Counter()
        for text in texts:
            frequencies.update(WORD_RE.findall(str(text).lower()))

        words = [
            word
            for word, count in frequencies.items()
            if count >= min_freq and word not in {PAD_TOKEN, UNK_TOKEN}
        ]
        # Deterministic order: descending frequency, then alphabetically.
        words.sort(key=lambda word: (-frequencies[word], word))

        if vocab_size is not None:
            words = words[: max(0, vocab_size - 2)]

        vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        vocab.update({word: index + 2 for index, word in enumerate(words)})
        return cls(vocab)

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        r"""
        encode(text, max_len=None) -> list[int]

        Encode a text into a list of token ids.

        Args:
            text (str): The text to encode.
            max_len (int, optional): Truncate the encoded ids to this length.
                Default: ``None``.

        Returns:
            list[int]: The token ids, with unknown tokens mapped to
            ``unk_token_id``.
        """
        ids = [
            self._vocab.get(token, self.unk_token_id)
            for token in WORD_RE.findall(str(text).lower())
        ]
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def decode(self, ids: list[int] | torch.Tensor) -> list[str]:
        r"""
        decode(ids) -> list[str]

        Decode a list of token ids into tokens.

        Args:
            ids (list[int] | Tensor): Token ids to decode.

        Returns:
            list[str]: The decoded tokens, with unknown ids mapped to
            ``unk_token``.
        """
        id_to_token = {index: token for token, index in self._vocab.items()}
        return [id_to_token.get(int(token_id), UNK_TOKEN) for token_id in ids]

    def save_json(self, path: str | Path) -> None:
        r"""
        save_json(path) -> None

        Save the tokenizer vocabulary to a JSON file.

        Args:
            path (str | Path): Path to write the JSON file to.
        """
        payload = {
            "pad_token": self.pad_token,
            "unk_token": self.unk_token,
            "vocab": dict(sorted(self._vocab.items(), key=lambda item: item[1])),
        }
        Path(path).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "WordTokenizer":
        r"""
        load_json(path) -> WordTokenizer

        Load a tokenizer vocabulary from a JSON file written by
        :meth:`save_json`.

        Args:
            path (str | Path): Path to the JSON file.

        Returns:
            WordTokenizer: A tokenizer restored from the saved vocabulary.
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            payload["vocab"],
            pad_token=payload["pad_token"],
            unk_token=payload["unk_token"],
        )


class LlamaTokenizerWrapper:
    r"""
    LlamaTokenizerWrapper(model_name="meta-llama/Llama-3.2-1B")

    Wrapper around Hugging Face ``AutoTokenizer`` for Llama-3.2-1B, exposing
    the same interface as :class:`WordTokenizer` so it can be dropped into the
    data pipeline.

    Llama-3.2-1B has no dedicated pad or unknown token; this wrapper assigns
    ``eos_token_id`` as both (id 128001).  Encoding uses
    ``add_special_tokens=False`` so no ``<|begin_of_text|>`` is prepended.

    Args:
        model_name (str, optional): Hugging Face model id for the tokenizer.
            Default: ``"meta-llama/Llama-3.2-1B"``.
    """

    def __init__(self, model_name: str = DEFAULT_LLAMA_MODEL) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Llama-3.2-1B has no pad token; reuse eos_token_id for padding.
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        # No unk token either; reuse eos_token_id for unknowns.
        if self._tokenizer.unk_token_id is None:
            self._tokenizer.unk_token = self._tokenizer.eos_token

    @property
    def pad_token_id(self) -> int:
        r"""int: The vocabulary id used for padding (eos_token_id = 128001)."""
        return self._tokenizer.pad_token_id

    @property
    def unk_token_id(self) -> int:
        r"""int: The vocabulary id used for unknown tokens (eos_token_id = 128001)."""
        return self._tokenizer.unk_token_id

    def __len__(self) -> int:
        return self._tokenizer.vocab_size

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        r"""
        encode(text, max_len=None) -> list[int]

        Encode a text into a list of token ids.

        Args:
            text (str): The text to encode.
            max_len (int, optional): Truncate the encoded ids to this length.
                Default: ``None``.

        Returns:
            list[int]: The token ids.
        """
        ids = self._tokenizer.encode(str(text), add_special_tokens=False)
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def decode(self, ids: list[int] | torch.Tensor) -> list[str]:
        r"""
        decode(ids) -> list[str]

        Decode a list of token ids into token strings.

        Args:
            ids (list[int] | Tensor): Token ids to decode.

        Returns:
            list[str]: The decoded token strings, one per id.
        """
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return self._tokenizer.convert_ids_to_tokens(ids)

    def save_json(self, path: str | Path) -> None:
        r"""
        save_json(path) -> None

        Save the tokenizer's vocab and special-token ids to JSON.

        Args:
            path (str | Path): Path to write the JSON file to.
        """
        payload = {
            "model_name": DEFAULT_LLAMA_MODEL,
            "pad_token_id": self.pad_token_id,
            "unk_token_id": self.unk_token_id,
            "vocab_size": len(self),
        }
        Path(path).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "LlamaTokenizerWrapper":
        r"""
        load_json(path) -> LlamaTokenizerWrapper

        Load a tokenizer wrapper from a JSON file written by
        :meth:`save_json`.

        Args:
            path (str | Path): Path to the JSON file.

        Returns:
            LlamaTokenizerWrapper: A tokenizer restored from the saved config.
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(model_name=payload.get("model_name", DEFAULT_LLAMA_MODEL))


class ByteTokenizer:
    r"""
    ByteTokenizer()

    UTF-8 byte-level tokenizer with a fixed 257-entry vocabulary.

    Every byte ``b`` in ``[0, 255]`` maps to id ``b + 1``; id ``0`` is
    reserved for padding so ``pad_token_id = 0`` never collides with data
    and mask inference from ``input_ids != pad_token_id`` keeps working.
    No unknown token is needed because every UTF-8 byte is representable.
    """

    VOCAB_SIZE = 257  # pad (0) + 256 byte values (1..256)

    @property
    def pad_token_id(self) -> int:
        r"""int: The vocabulary id used for padding (always ``0``)."""
        return 0

    def __len__(self) -> int:
        return self.VOCAB_SIZE

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        r"""
        encode(text, max_len=None) -> list[int]

        Encode a text into UTF-8 byte ids.

        Args:
            text (str): The text to encode.
            max_len (int, optional): Truncate the encoded ids to this length.
                Default: ``None``.

        Returns:
            list[int]: Byte ids in ``[1, 256]``.
        """
        ids = [byte + 1 for byte in str(text).encode("utf-8")]
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def decode(self, ids: list[int] | torch.Tensor) -> list[str]:
        r"""
        decode(ids) -> list[str]

        Decode byte ids into per-id strings.

        Each id is decoded independently with ``errors="replace"``, so
        multi-byte UTF-8 characters split across ids decode to replacement
        characters; use ASCII text for lossless round-trips.

        Args:
            ids (list[int] | Tensor): Byte ids to decode.

        Returns:
            list[str]: One decoded string per id (padding ids decode to ``""``).
        """
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return [
            ""
            if int(token_id) == 0
            else bytes([int(token_id) - 1]).decode("utf-8", errors="replace")
            for token_id in ids
        ]

    def save_json(self, path: str | Path) -> None:
        r"""
        save_json(path) -> None

        Save the tokenizer descriptor to a JSON file.

        Args:
            path (str | Path): Path to write the JSON file to.
        """
        payload = {
            "type": "byte",
            "pad_token_id": self.pad_token_id,
            "vocab_size": len(self),
        }
        Path(path).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "ByteTokenizer":
        r"""
        load_json(path) -> ByteTokenizer

        Load a byte tokenizer from a JSON file written by :meth:`save_json`.

        Args:
            path (str | Path): Path to the JSON file.

        Returns:
            ByteTokenizer: A tokenizer restored from the saved config.

        Raises:
            ValueError: If the payload was not written by :meth:`save_json`.
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "byte":
            raise ValueError("not a byte tokenizer payload")
        return cls()


class TokenizedSequenceDataset(torch.utils.data.Dataset):
    r"""
    TokenizedSequenceDataset(tokenized_sequences, targets, max_seq_len=128, target_dtype=torch.long)

    Lightweight Dataset holding variable-length token ID lists and targets.

    Args:
        tokenized_sequences (list[list[int] | Tensor]): Variable-length token
            id sequences, truncated to ``max_seq_len``.
        targets (list[int | float] | Tensor): Targets aligned with the
            sequences.
        max_seq_len (int, optional): Maximum sequence length; longer sequences
            are truncated. Default: ``128``.
        target_dtype (torch.dtype, optional): Dtype of the targets tensor.
            Default: ``torch.long``.

    Raises:
        ValueError: If ``tokenized_sequences`` and ``targets`` have different
            lengths.
    """

    def __init__(
        self,
        tokenized_sequences: list[list[int] | torch.Tensor],
        targets: list[int | float] | torch.Tensor,
        max_seq_len: int = 128,
        target_dtype: torch.dtype = torch.long,
    ) -> None:
        if len(tokenized_sequences) != len(targets):
            raise ValueError(
                "tokenized_sequences and targets must have the same length."
            )

        self.sequences = [
            torch.as_tensor(seq[:max_seq_len], dtype=torch.long)
            for seq in tokenized_sequences
        ]
        self.targets = torch.as_tensor(targets, dtype=target_dtype)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.targets[idx]


def collate_padded_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    pad_token_id: int = 0,
) -> dict[str, torch.Tensor]:
    r"""
    collate_padded_batch(batch, pad_token_id=0) -> dict[str, Tensor]

    Pad variable-length sequences in a batch and build ``attention_mask``.

    Args:
        batch (list[tuple[Tensor, Tensor]]): A list of ``(input_ids, labels)``
            pairs from the dataset.
        pad_token_id (int, optional): The token id used for padding.
            Default: ``0``.

    Returns:
        dict[str, Tensor]: A dict with keys ``"input_ids"``,
        ``"attention_mask"``, and ``"labels"``.
    """
    sequences, targets = zip(*batch)
    padded_ids = torch.nn.utils.rnn.pad_sequence(
        sequences, batch_first=True, padding_value=pad_token_id
    )
    attention_mask = (padded_ids != pad_token_id).long()
    return {
        "input_ids": padded_ids,
        "attention_mask": attention_mask,
        "labels": torch.stack(targets),
    }


def _numericalize(
    dataset: Dataset,
    tokenizer: WordTokenizer | LlamaTokenizerWrapper | ByteTokenizer,
    task_type: TaskType,
    label2id: dict[Any, int] | None,
    max_seq_len: int,
) -> tuple[list[list[int]], list[int | float], torch.dtype]:
    r"""
    _numericalize(dataset, tokenizer, task_type, label2id, max_seq_len) -> (sequences, targets, target_dtype)

    Numericalize a dataset split into token id sequences and targets.

    Args:
        dataset (Dataset): The Hugging Face dataset split.
        tokenizer (WordTokenizer | LlamaTokenizerWrapper | ByteTokenizer): The
            tokenizer to encode texts.
        task_type (TaskType): Either ``"classification"`` or ``"regression"``.
        label2id (dict[Any, int] | None): Label-to-id mapping, required for
            classification tasks.
        max_seq_len (int): Maximum sequence length for truncation.

    Returns:
        tuple[list[list[int]], list[int | float], torch.dtype]: The
        ``(sequences, targets, target_dtype)`` triple.

    Raises:
        ValueError: If ``label2id`` is ``None`` for a classification task.
    """
    sequences = [
        tokenizer.encode(text, max_len=max_seq_len) for text in dataset["text"]
    ]
    if task_type == "classification":
        if label2id is None:
            raise ValueError("label2id is required for classification tasks")
        targets = [label2id[label] for label in dataset["label"]]
        target_dtype = torch.long
    else:
        targets = [float(label) for label in dataset["label"]]
        target_dtype = torch.float32
    return sequences, targets, target_dtype


def build_dataloaders_from_hf(
    dataset_name: str,
    *,
    tokenizer: WordTokenizer | LlamaTokenizerWrapper | ByteTokenizer | None = None,
    task_type: TaskType = "classification",
    text_column: str | None = None,
    label_column: str | None = None,
    max_seq_len: int = 96,
    batch_size: int = 64,
    num_workers: int = 2,
    seed: int = 42,
    train_split: str = "train",
    val_split: str | None = "validation",
    test_split: str | None = "test",
    max_samples: int | None = None,
    vocab_size: int | None = None,
    pretrained_tokenizer: str | None = None,
) -> dict[str, Any]:
    r"""
    build_dataloaders_from_hf(dataset_name, *, tokenizer=None, task_type="classification", text_column=None, label_column=None, max_seq_len=96, batch_size=64, num_workers=2, seed=42, train_split="train", val_split="validation", test_split="test", max_samples=None, vocab_size=None, pretrained_tokenizer=None) -> dict[str, Any]

    Load a text dataset from the Hugging Face Hub and build DataLoaders.

    The text and label columns are inferred from common names when not given
    (candidates: :data:`TEXT_COLUMN_CANDIDATES` / :data:`LABEL_COLUMN_CANDIDATES`).
    The tokenizer is trained on the training split only when not provided,
    keeping the vocabulary capped at ``vocab_size``.  When ``pretrained_tokenizer``
    is set (e.g. ``"meta-llama/Llama-3.2-1B"``), a :class:`LlamaTokenizerWrapper`
    is loaded instead of training a new :class:`WordTokenizer`.

    Args:
        dataset_name (str): Hugging Face dataset id.
        tokenizer (WordTokenizer | LlamaTokenizerWrapper | ByteTokenizer, optional): A pre-trained
            tokenizer. If ``None`` and ``pretrained_tokenizer`` is set, one is
            loaded from that model id.  If both are ``None``, a
            :class:`WordTokenizer` is trained on the training split.
            Default: ``None``.
        task_type (TaskType, optional): Either ``"classification"`` or
            ``"regression"``. Default: ``"classification"``.
        text_column (str, optional): Text column name. If ``None``, inferred
            from :data:`TEXT_COLUMN_CANDIDATES`. Default: ``None``.
        label_column (str, optional): Label/score column name. If ``None``,
            inferred from :data:`LABEL_COLUMN_CANDIDATES`. Default: ``None``.
        max_seq_len (int, optional): Maximum sequence length. Default: ``96``.
        batch_size (int, optional): DataLoader batch size. Default: ``64``.
        num_workers (int, optional): DataLoader worker count. Default: ``2``.
        seed (int, optional): Deterministic split seed. Default: ``42``.
        train_split (str, optional): Name of the train split. Default: ``"train"``.
        val_split (str, optional): Name of the validation split, or ``None``.
            Default: ``"validation"``.
        test_split (str, optional): Name of the test split, or ``None``.
            Default: ``"test"``.
        max_samples (int, optional): Cap the number of training examples.
            Default: ``None``.
        vocab_size (int, optional): Maximum tokenizer vocabulary size (only
            used when training a :class:`WordTokenizer`). Default: ``None``.
        pretrained_tokenizer (str, optional): Hugging Face model id of a
            pretrained tokenizer to load (e.g. ``"meta-llama/Llama-3.2-1B"``).
            Default: ``None``.

    Returns:
        dict[str, Any]: A dict with keys ``train_loader``, ``val_loader``,
        ``test_loader`` (``None`` when no test split exists), ``tokenizer``,
        ``label2id``, ``id2label``, and ``num_classes`` (classification only).

    Raises:
        ValueError: If the text or label column cannot be inferred from the
            dataset.
    """
    raw = load_dataset(dataset_name)
    train_raw, val_raw, test_raw = _resolve_splits(
        raw, train_split, val_split, test_split, seed
    )

    if max_samples is not None:
        train_raw = train_raw.select(range(min(max_samples, len(train_raw))))

    text_column = text_column or _first_match(
        train_raw.column_names, TEXT_COLUMN_CANDIDATES
    )
    label_column = label_column or _first_match(
        train_raw.column_names, LABEL_COLUMN_CANDIDATES
    )
    if text_column is None:
        raise ValueError(f"Could not infer text column from {train_raw.column_names!r}")
    if label_column is None:
        raise ValueError(
            f"Could not infer label column from {train_raw.column_names!r}"
        )

    rename = {text_column: "text", label_column: "label"}
    train_raw = train_raw.select_columns(list(rename)).rename_columns(rename)
    if val_raw is not None:
        val_raw = val_raw.select_columns(list(rename)).rename_columns(rename)
    if test_raw is not None:
        test_raw = test_raw.select_columns(list(rename)).rename_columns(rename)

    train_texts = list(train_raw["text"])
    if tokenizer is None:
        if pretrained_tokenizer is not None:
            tokenizer = LlamaTokenizerWrapper(model_name=pretrained_tokenizer)
        else:
            tokenizer = WordTokenizer.train_from_texts(
                train_texts, vocab_size=vocab_size
            )

    label2id: dict[Any, int] | None = None
    id2label: dict[int, Any] | None = None
    num_classes: int | None = None
    if task_type == "classification":
        label2id = {
            label: index for index, label in enumerate(sorted(set(train_raw["label"])))
        }
        id2label = {index: label for label, index in label2id.items()}
        num_classes = len(label2id)

    pad_token_id = tokenizer.pad_token_id
    collate_fn = partial(collate_padded_batch, pad_token_id=pad_token_id)
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": collate_fn,
        "persistent_workers": num_workers > 0,
    }

    train_sequences, train_targets, target_dtype = _numericalize(
        train_raw, tokenizer, task_type, label2id, max_seq_len
    )
    train_dataset = TokenizedSequenceDataset(
        train_sequences,
        train_targets,
        max_seq_len=max_seq_len,
        target_dtype=target_dtype,
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)

    val_loader: DataLoader | None = None
    if val_raw is not None:
        val_sequences, val_targets, _ = _numericalize(
            val_raw, tokenizer, task_type, label2id, max_seq_len
        )
        val_dataset = TokenizedSequenceDataset(
            val_sequences,
            val_targets,
            max_seq_len=max_seq_len,
            target_dtype=target_dtype,
        )
        val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    test_loader: DataLoader | None = None
    if test_raw is not None:
        test_sequences, test_targets, _ = _numericalize(
            test_raw, tokenizer, task_type, label2id, max_seq_len
        )
        test_dataset = TokenizedSequenceDataset(
            test_sequences,
            test_targets,
            max_seq_len=max_seq_len,
            target_dtype=target_dtype,
        )
        test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "tokenizer": tokenizer,
        "label2id": label2id,
        "id2label": id2label,
        "num_classes": num_classes,
    }
