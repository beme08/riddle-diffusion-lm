"""Tests for checkpoint loading and migration."""

import sys
import os
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

import torch
from riddle_diffusion import (
    DiffusionModel, _load_checkpoint_and_rebuild, _make_checkpoint_dict
)


class FakeArgs:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def test_make_checkpoint_dict():
    """_make_checkpoint_dict bundles vocab metadata."""
    model = DiffusionModel(
        vocab_size=16, d_model=32, n_layers=2, n_heads=2,
        d_ff=128, max_q_len=28, max_a_len=4
    )
    model.vocab = {"<pad>": 0, "<unk>": 1, "a": 2}
    model.inv_vocab = {0: "<pad>", 1: "<unk>", 2: "a"}
    args = FakeArgs(
        T=100, d_model=32, n_layers=2, n_heads=2,
        d_ff=128, lr=0.001, steps=50, seed=42, q_len=28, a_len=4,
    )
    ckpt = _make_checkpoint_dict(model, None, args)

    assert "model" in ckpt
    assert "args" in ckpt
    assert "vocab" in ckpt
    assert "inv_vocab" in ckpt
    assert "tokenizer_pattern" in ckpt
    assert isinstance(ckpt["vocab"], dict)
    assert isinstance(ckpt["inv_vocab"], dict)


def test_checkpoint_round_trip():
    """Save and load a checkpoint preserves model weights."""
    model = DiffusionModel(
        vocab_size=4, d_model=32, n_layers=2, n_heads=2,
        d_ff=128, max_q_len=28, max_a_len=4
    )
    args = FakeArgs(
        T=100, d_model=32, n_layers=2, n_heads=2,
        d_ff=128, lr=0.001, steps=50, seed=42,
        q_len=28, a_len=4,
    )
    model.vocab = {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3}
    model.inv_vocab = {0: "<pad>", 1: "<unk>", 2: "a", 3: "b"}
    ckpt = _make_checkpoint_dict(model, None, args)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp_path = f.name
        torch.save(ckpt, tmp_path)

    model2, sched2, ckpt_raw = _load_checkpoint_and_rebuild(tmp_path, device="cpu")
    assert model2.vocab_size == 4
    assert model2.d_model == 32
    assert ckpt_raw["tokenizer_pattern"]
    assert model2.emb.weight.shape[0] == 4

    os.unlink(tmp_path)


def test_checkpoint_vocab_missing_exits():
    """Loading a checkpoint without vocab raises SystemExit."""
    model = DiffusionModel(
        vocab_size=16, d_model=32, n_layers=2, n_heads=2,
        d_ff=128, max_q_len=28, max_a_len=4
    )
    args = FakeArgs(T=100, d_model=32, n_layers=2, n_heads=2, d_ff=128,
                    q_len=28, a_len=4)
    ckpt = _make_checkpoint_dict(model, None, args)
    ckpt["vocab"] = None
    ckpt["inv_vocab"] = None

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp_path = f.name
        torch.save(ckpt, tmp_path)

    with pytest.raises(SystemExit):
        _load_checkpoint_and_rebuild(tmp_path, device="cpu")

    os.unlink(tmp_path)
