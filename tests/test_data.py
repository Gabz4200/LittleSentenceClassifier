r"""Tests for tokenization, collation, and Hugging Face dataset wiring helpers."""

from pathlib import Path

import pytest
import torch
from datasets import Dataset, DatasetDict

from littlesentenceclassifier.data import (
    LABEL_COLUMN_CANDIDATES,
    TEXT_COLUMN_CANDIDATES,
    ByteTokenizer,
    TokenizedSequenceDataset,
    WordTokenizer,
    _first_match,
    _numericalize,
    _resolve_splits,
    collate_padded_batch,
)


def test_tokenizer_reserved_ids_and_determinism() -> None:
    texts = ["Hello, world!", "hello there", "World of hello."]
    tokenizer = WordTokenizer.train_from_texts(texts)
    assert tokenizer.pad_token_id == 0
    assert tokenizer.unk_token_id == 1
    assert len(tokenizer) == 2 + 7  # pad, unk, hello, world, there, of, .

    ids = tokenizer.encode("Hello, unknown word!")
    assert ids[0] == tokenizer._vocab["hello"]
    assert ids[2] == tokenizer.unk_token_id  # "unknown" is out of vocabulary
    assert tokenizer.encode("zzzqwerty") == [tokenizer.unk_token_id]

    # Training twice on the same texts yields the same vocabulary.
    again = WordTokenizer.train_from_texts(texts)
    assert again.encode("Hello, world!") == tokenizer.encode("Hello, world!")
    assert len(again) == len(tokenizer)


def test_tokenizer_truncation_and_vocab_cap() -> None:
    texts = ["a b c d e f g"] * 10
    tokenizer = WordTokenizer.train_from_texts(texts, vocab_size=5, min_freq=1)
    assert len(tokenizer) <= 5

    encoded = tokenizer.encode("a b c d e f g h i", max_len=3)
    assert len(encoded) == 3


def test_tokenizer_save_load_roundtrip(tmp_path) -> None:
    tokenizer = WordTokenizer.train_from_texts(["one two", "three four"])
    path = tmp_path / "tokenizer.json"
    tokenizer.save_json(path)
    loaded = WordTokenizer.load_json(path)
    assert loaded.pad_token_id == 0
    assert loaded.unk_token_id == tokenizer.unk_token_id
    assert len(loaded) == len(tokenizer)
    assert loaded.encode("one two three") == tokenizer.encode("one two three")


def test_collate_padded_batch_builds_mask_and_labels() -> None:
    dataset = TokenizedSequenceDataset([[1, 2, 3], [4], [5, 6]], [0, 1, 0])
    batch = [dataset[i] for i in range(3)]
    padded = collate_padded_batch(batch, pad_token_id=0)

    assert padded["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0], [5, 6, 0]]
    assert padded["attention_mask"].tolist() == [
        [1, 1, 1],
        [1, 0, 0],
        [1, 1, 0],
    ]
    assert padded["labels"].tolist() == [0, 1, 0]


def test_column_inference_from_candidates() -> None:
    assert _first_match(["review_text", "stars"], TEXT_COLUMN_CANDIDATES) is None
    assert _first_match(["sentence", "rating"], TEXT_COLUMN_CANDIDATES) == "sentence"
    assert _first_match(["sentence", "rating"], LABEL_COLUMN_CANDIDATES) == "rating"
    assert _first_match(["label"], TEXT_COLUMN_CANDIDATES) is None


def test_resolve_splits_cars_missing_splits_deterministically() -> None:
    data = Dataset.from_dict({"text": ["a b"] * 20, "label": [0, 1] * 10})

    train, val, test = _resolve_splits(data, "train", None, None, seed=42)
    assert val is not None and test is not None
    assert len(train) + len(val) + len(test) == 20
    assert len(train) == 14 and len(val) == 2 and len(test) == 4

    # Existing splits are honored; only missing ones are carved.
    ddict = DatasetDict({"train": data, "test": data})
    train, val, test = _resolve_splits(ddict, "train", "validation", "test", seed=42)
    assert val is not None and test is not None
    assert len(train) == 18 and len(val) == 2 and len(test) == 20


def test_byte_tokenizer_ids_roundtrip_and_truncation() -> None:
    tokenizer = ByteTokenizer()
    assert tokenizer.pad_token_id == 0
    assert len(tokenizer) == 257

    ids = tokenizer.encode("Hi!")
    assert ids == [ord("H") + 1, ord("i") + 1, ord("!") + 1]
    assert all(1 <= token_id <= 256 for token_id in ids)
    assert "".join(tokenizer.decode(ids)) == "Hi!"
    # Tensor input decodes the same way; padding ids decode to "".
    assert tokenizer.decode(torch.tensor(ids)) == ["H", "i", "!"]
    assert tokenizer.decode([0, ord("a") + 1]) == ["", "a"]

    assert tokenizer.encode("hello", max_len=3) == [ord(c) + 1 for c in "hel"]
    # Multi-byte UTF-8 characters expand to their byte sequences.
    assert len(tokenizer.encode("é")) == 2


def test_byte_tokenizer_save_load_roundtrip(tmp_path: Path) -> None:
    tokenizer = ByteTokenizer()
    path = tmp_path / "byte_tokenizer.json"
    tokenizer.save_json(path)
    loaded = ByteTokenizer.load_json(path)
    assert len(loaded) == len(tokenizer)
    assert loaded.pad_token_id == tokenizer.pad_token_id
    assert loaded.encode("abc") == tokenizer.encode("abc")


def test_byte_tokenizer_load_json_rejects_foreign_payload(tmp_path: Path) -> None:
    path = tmp_path / "word_tokenizer.json"
    path.write_text('{"type": "word"}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a byte tokenizer"):
        ByteTokenizer.load_json(path)


def test_byte_tokenizer_numericalizes_and_collates() -> None:
    dataset = Dataset.from_dict({"text": ["Hi!", "Bye"], "label": [0, 1]})
    sequences, targets, target_dtype = _numericalize(
        dataset, ByteTokenizer(), "classification", {0: 0, 1: 1}, max_seq_len=16
    )
    assert sequences[0] == [ord(c) + 1 for c in "Hi!"]
    assert targets == [0, 1]
    assert target_dtype == torch.long

    # Byte ids are in [1, 256], so collate padding (id 0) never collides.
    batch = [
        (torch.as_tensor(sequence), torch.as_tensor(target))
        for sequence, target in zip(sequences, targets)
    ]
    padded = collate_padded_batch(batch, pad_token_id=0)
    assert padded["attention_mask"].tolist() == [
        [1, 1, 1],
        [1, 1, 1],
    ]
    assert padded["input_ids"].min().item() >= 1
