#!/usr/bin/env python3
"""CLI for Diffusion-LM Riddle Solver.

Auto-downloads model weights from Hugging Face on first run.

Usage:
    riddle-solve "i have a head and a tail what am i"
    riddle-solve                          # interactive REPL
    riddle-solve --show-candidates "what can you catch but not throw"
    riddle-solve --k-samples 20 --device mps "what gets wetter the more it dries"
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from riddle_diffusion import DiffusionModel, Schedule, tokenize, encode, decode, normalize_answer

HF_REPO = "Bimaldo/riddle-diffusion-phase3"
HF_BASE = f"https://huggingface.co/{HF_REPO}/resolve/main"
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "riddle-diffusion")
FILES = {
    "model.safetensors": f"{HF_BASE}/model.safetensors",
    "vocab.json": f"{HF_BASE}/vocab.json",
    "config.json": f"{HF_BASE}/config.json",
}


def _download(url, dest):
    print(f"Downloading {os.path.basename(dest)}...", end=" ", flush=True)
    urllib.request.urlretrieve(url, dest)
    size = os.path.getsize(dest)
    print(f"done ({size / 1024 / 1024:.1f} MB)")


def ensure_downloaded():
    os.makedirs(CACHE_DIR, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(CACHE_DIR, name)
        if not os.path.exists(path):
            _download(url, path)


def load_model(device):
    ensure_downloaded()

    with open(os.path.join(CACHE_DIR, "config.json")) as f:
        config = json.load(f)

    with open(os.path.join(CACHE_DIR, "vocab.json")) as f:
        vocab = json.load(f)

    inv_vocab = {int(v): k for k, v in vocab.items()}

    model = DiffusionModel(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        n_layers=config["n_layers"],
        n_heads=config["n_heads"],
        d_ff=config["d_ff"],
        max_q_len=config["q_len"],
        max_a_len=config["a_len"],
    ).to(device)

    ckpt_path = os.path.join(CACHE_DIR, "model.safetensors")
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    model.eval()
    model.vocab = vocab
    model.inv_vocab = inv_vocab

    schedule = Schedule(config["T"], device=device)

    return model, schedule, config, vocab, inv_vocab


@torch.no_grad()
def predict_one(model, schedule, config, vocab, inv_vocab, riddle_text, device,
                k_samples=10):
    a_len = config["a_len"]
    q_len = config["q_len"]

    tokens = tokenize(riddle_text)[:q_len]
    riddle_ids = encode(tokens, vocab, q_len)
    riddle_tensor = torch.tensor([riddle_ids], device=device)
    actual_len = min(len(tokens), q_len)
    riddle_mask = torch.zeros(1, q_len, dtype=torch.bool, device=device)
    riddle_mask[0, :actual_len] = True

    memory = model.encode(riddle_tensor, riddle_mask)

    # Reverse diffusion
    x_t = torch.randn(k_samples, a_len, model.d_model, device=device)
    mem = memory.expand(k_samples, -1, -1).contiguous()
    rmask = riddle_mask.expand(k_samples, -1).contiguous()

    for t in range(schedule.T, 0, -1):
        tt = torch.full((k_samples,), t, device=device, dtype=torch.long)
        ans_mask = torch.ones(k_samples, a_len, dtype=torch.bool, device=device)

        _, _, clamp_scores = model(x_t, tt, mem, rmask, ans_mask)
        token_ids = clamp_scores.argmax(dim=-1)
        x0_clamped = model.emb(token_ids)

        if t > 1:
            mu, sigma = schedule.q_posterior(x0_clamped, x_t, tt)
            x_t = mu + sigma * torch.randn_like(mu)
        else:
            x_t = x0_clamped

    # Decode candidates
    candidates = []
    for b in range(k_samples):
        ids = token_ids[b]
        canon = normalize_answer(decode(ids.tolist(), inv_vocab))
        candidates.append(canon)

    # Majority vote
    counts = Counter(candidates)
    max_count = max(counts.values())
    tied = [c for c, n in counts.items() if n == max_count]

    if len(tied) == 1:
        winner = tied[0]
    else:
        winner = sorted(tied)[0]

    return winner, candidates, dict(counts)


def _auto_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    default_device = _auto_device()
    parser = argparse.ArgumentParser(
        description="Diffusion-LM Riddle Solver",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  riddle-solve \"i have a head and a tail what am i\"\n"
            "  riddle-solve  # interactive REPL\n"
        ),
    )
    parser.add_argument("riddle", nargs="?", help="Riddle to solve")
    parser.add_argument("--device", default=default_device,
                        help=f"Device: cpu, mps, cuda (default: {default_device})")
    parser.add_argument("--k-samples", type=int, default=10,
                        help="Number of diffusion samples (default: 10)")
    parser.add_argument("--show-candidates", action="store_true",
                        help="Show all candidate answers")
    args = parser.parse_args()

    start = time.time()
    model, schedule, config, vocab, inv_vocab = load_model(args.device)
    load_time = time.time() - start
    print(f"Model loaded in {load_time:.1f}s (--device {args.device})", flush=True)

    if args.riddle:
        sol_start = time.time()
        winner, candidates, counts = predict_one(
            model, schedule, config, vocab, inv_vocab,
            args.riddle, args.device, args.k_samples,
        )
        sol_time = time.time() - sol_start

        print(f"Riddle: {args.riddle}")
        print(f"Answer: {winner}")
        if args.show_candidates:
            print(f"Candidates ({args.k_samples} samples):")
            for text, n in sorted(counts.items(), key=lambda x: -x[1]):
                bar = "#" * n
                print(f"  {text:<20} ({n:>2}) {bar}")
        else:
            unique = len(set(candidates))
            print(f"({unique}/{args.k_samples} unique candidates in {sol_time:.2f}s)")
    else:
        print("Interactive mode. Ctrl+D to exit.")
        print()
        while True:
            try:
                line = input("riddle> ")
            except EOFError:
                break
            if not line.strip():
                continue
            winner, candidates, _ = predict_one(
                model, schedule, config, vocab, inv_vocab,
                line, args.device, args.k_samples,
            )
            print(f"  {winner}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
