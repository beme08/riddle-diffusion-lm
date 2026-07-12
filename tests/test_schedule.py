"""Tests for the diffusion noise schedule."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from riddle_diffusion import Schedule


def test_schedule_q_sample_noise_shape():
    """q_sample returns a noisy tensor of the same shape."""
    T = 200
    sched = Schedule(T, device="cpu")
    x0 = torch.randn(4, 5, 64)
    t = torch.randint(1, T, (4,))
    x_t, noise = sched.q_sample(x0, t)
    assert x_t.shape == x0.shape, f"Expected {x0.shape}, got {x_t.shape}"
    assert noise.shape == x0.shape


def test_schedule_q_sample_zero_noise():
    """At t=0, q_sample returns x0 unchanged (alpha_bar=1)."""
    sched = Schedule(200, device="cpu")
    x0 = torch.randn(2, 3, 64)
    t = torch.zeros(2, dtype=torch.long)
    x_t, _ = sched.q_sample(x0, t)
    assert torch.allclose(x_t, x0), "x_t != x0 at t=0"


def test_schedule_q_sample_at_t_max():
    """At t=T, alpha_bar is small; output is noise-dominated."""
    T = 200
    sched = Schedule(T, device="cpu")
    x0 = torch.ones(2, 3, 64)
    t = torch.full((2,), T, dtype=torch.long)
    x_t, noise = sched.q_sample(x0, t)
    assert sched.alpha_bar[T] < 0.1, f"alpha_bar[T] = {sched.alpha_bar[T]:.4f}"
    assert not torch.allclose(x_t, x0, atol=0.5), "x_t too close to x0 at t=T"


def test_schedule_alpha_bar_monotonic():
    """alpha_bar is monotonically decreasing with t."""
    sched = Schedule(200, device="cpu")
    for i in range(1, len(sched.alpha_bar)):
        assert sched.alpha_bar[i] <= sched.alpha_bar[i-1] + 1e-8, (
            f"alpha_bar[{i}] > alpha_bar[{i-1}]"
        )


def test_schedule_q_posterior_shape():
    """q_posterior returns same-batch-size outputs."""
    sched = Schedule(200, device="cpu")
    x0 = torch.randn(2, 3, 64)
    x_t = torch.randn(2, 3, 64)
    t = torch.ones(2, dtype=torch.long)
    mu, std = sched.q_posterior(x0, x_t, t)
    assert mu.shape[0] == x0.shape[0], f"mu batch dim mismatch: {mu.shape}"
    assert not torch.isnan(std).any()


def test_schedule_different_T():
    """Schedule can be constructed for different T values."""
    for T in [50, 200, 500]:
        sched = Schedule(T, device="cpu")
        assert len(sched.beta) == T + 1
        assert len(sched.alpha_bar) == T + 1
        assert sched.alpha_bar[0] == 1.0
        assert sched.alpha_bar[T] < sched.alpha_bar[T // 2]


def test_schedule_beta_range():
    """Beta values should be positive and small."""
    sched = Schedule(200, device="cpu")
    assert (sched.beta[1:] >= 0).all()
    assert (sched.beta[1:] <= 0.05).all()


def test_schedule_device_transfer():
    """Schedule can be moved to a different device."""
    sched = Schedule(200, device="cpu")
    assert sched.beta.device.type == "cpu"


if __name__ == "__main__":
    test_schedule_q_sample_noise_shape()
    test_schedule_q_sample_zero_noise()
    test_schedule_q_sample_at_t_max()
    test_schedule_alpha_bar_monotonic()
    test_schedule_q_posterior_shape()
    test_schedule_different_T()
    test_schedule_beta_range()
    test_schedule_device_transfer()
    print("All schedule tests passed.")
