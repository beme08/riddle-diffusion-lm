"""Tests for vocabulary and tokenization."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from riddle_diffusion import (
    tokenize, build_vocab, encode, decode, normalize_answer, canonicalize_text
)


def test_tokenize_lowercase():
    assert tokenize("What has keys") == ["what", "has", "keys"]


def test_tokenize_punctuation():
    assert tokenize("can't open!") == ["can't", "open"]


def test_tokenize_numbers():
    assert tokenize("100 years") == ["100", "years"]


def test_build_vocab_contains_pad_unk():
    vocab = build_vocab(["hello world"])
    assert vocab["<pad>"] == 0
    assert vocab["<unk>"] == 1


def test_build_vocab_unique():
    vocab = build_vocab(["a b a"])
    assert len(vocab) == 4  # <pad>, <unk>, a, b


def test_encode_padding():
    vocab = {"<pad>": 0, "<unk>": 1, "a": 2}
    ids = encode(["a"], vocab, max_len=4)
    assert ids == [2, 0, 0, 0]


def test_encode_truncation():
    vocab = {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3}
    ids = encode(["a", "b", "c"], vocab, max_len=2)
    assert ids == [2, 3]


def test_encode_unknown():
    vocab = {"<pad>": 0, "<unk>": 1, "a": 2}
    ids = encode(["a", "xyz"], vocab, max_len=4)
    assert ids == [2, 1, 0, 0]


def test_decode():
    inv_vocab = {0: "<pad>", 1: "<unk>", 2: "a", 3: "b"}
    assert decode([2, 3, 0, 0], inv_vocab) == "a b"


def test_decode_handles_float():
    inv_vocab = {0: "<pad>", 1: "<unk>", 2: "a"}
    assert decode([2.0, 0.0], inv_vocab) == "a"


def test_normalize_answer_no_change():
    assert normalize_answer("a coin") == "a coin"


def test_normalize_answer_removes_trailing_duplicates():
    assert normalize_answer("a coin of of of") == "a coin of"


def test_normalize_answer_handles_empty():
    assert normalize_answer("") == ""


def test_canonicalize_text():
    assert canonicalize_text("Hello, World!") == "hello world"


if __name__ == "__main__":
    test_tokenize_lowercase()
    test_tokenize_punctuation()
    test_tokenize_numbers()
    test_build_vocab_contains_pad_unk()
    test_build_vocab_unique()
    test_encode_padding()
    test_encode_truncation()
    test_encode_unknown()
    test_decode()
    test_decode_handles_float()
    test_normalize_answer_no_change()
    test_normalize_answer_removes_trailing_duplicates()
    test_normalize_answer_handles_empty()
    test_canonicalize_text()
    print("All vocab tests passed.")
