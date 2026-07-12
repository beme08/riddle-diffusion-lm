# riddle_diffusion.py -- Diffusion-LM style model for solving riddles
# Li et al. 2022 formulation: bidirectional diffusion denoiser with
# weight-tied rounding and nearest-embedding clamping.

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PAD_ID = 0
UNK_ID = 1

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())

def build_vocab(texts):
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for text in texts:
        for tok in tokenize(text):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab

def encode(tokens, vocab, max_len):
    ids = [vocab.get(t, UNK_ID) for t in tokens[:max_len]]
    ids += [PAD_ID] * (max_len - len(ids))
    return ids

def decode(ids, inv_vocab):
    ids = [int(i) for i in ids if int(i) != PAD_ID]
    return " ".join(inv_vocab[i] for i in ids)

def normalize_answer(text):
    """Normalize answer: strip padding artifacts and trailing duplicates."""
    tokens = text.split()
    if not tokens:
        return ""
    # Remove trailing duplicates of any token seen earlier in the sequence
    result = [tokens[0]]
    seen = {tokens[0]}
    for t in tokens[1:]:
        if t in seen:
            continue
        seen.add(t)
        result.append(t)
    return " ".join(result)

def canonicalize(ids, inv_vocab):
    return decode(ids, inv_vocab).strip()

def canonicalize_text(text):
    return " ".join(tokenize(text)).strip()

# ---------------------------------------------------------------------------
# Built-in riddles (~95)
# ---------------------------------------------------------------------------

RIDDLES = [
    ("What has keys but can't open locks?", "piano"),
    ("What can you catch but not throw?", "cold"),
    ("What has a head and a tail but no body?", "coin"),
    ("What gets wetter the more it dries?", "towel"),
    ("What has words but never speaks?", "book"),
    ("What has a neck but no head?", "bottle"),
    ("What runs all around a backyard yet never moves?", "fence"),
    ("What has cities but no houses, forests but no trees, and rivers but no water?", "map"),
    ("What can travel around the world while staying in a corner?", "stamp"),
    ("What has many teeth but can't bite?", "comb"),
    ("What has a ring but no finger?", "phone"),
    ("What breaks when you say its name?", "silence"),
    ("What building has the most stories?", "library"),
    ("What has legs but doesn't walk?", "table"),
    ("What can fill a room but takes up no space?", "light"),
    ("What has an eye but cannot see?", "needle"),
    ("What has one head, one foot, and four legs?", "bed"),
    ("What can you break even if you never pick it up?", "promise"),
    ("What goes up but never comes down?", "age"),
    ("What is full of holes but still holds water?", "sponge"),
    ("What invention lets you look right through a wall?", "window"),
    ("What can you keep after giving to someone?", "word"),
    ("What has a bottom at the top?", "legs"),
    ("What five-letter word becomes shorter when you add two letters to it?", "short"),
    ("What tastes better than it smells?", "tongue"),
    ("What can you hold in your left hand but not in your right?", "right elbow"),
    ("What has a thumb and four fingers but is not alive?", "glove"),
    ("What has a spine but no bones?", "book"),
    ("What starts with e, ends with e, and has one letter in it?", "envelope"),
    ("What has ears but cannot hear?", "corn"),
    ("What has a bank but no money?", "river"),
    ("What has a face but no eyes, hands but no arms?", "clock"),
    ("What goes through cities and fields but never moves?", "road"),
    ("What has many keys but can't open a single lock?", "piano"),
    ("What can you make that no one can see?", "noise"),
    ("What comes once in a minute, twice in a moment, but never in a thousand years?", "m"),
    ("What has ten letters and starts with gas?", "automobile"),
    ("What can run but never walks, has a mouth but never talks?", "river"),
    ("What has a tongue but cannot taste?", "shoe"),
    ("What has four wheels and flies?", "garbage truck"),
    ("What is always in front of you but can't be seen?", "future"),
    ("What has a lock but no door?", "wrestling"),
    ("What gets sharper the more you use it?", "brain"),
    ("What can you hold without ever touching?", "breath"),
    ("What has a root that nobody sees?", "tooth"),
    ("What has a head and a tail that are one and the same?", "coin"),
    ("What can go through glass without breaking it?", "light"),
    ("What can be cracked, made, told, and played?", "joke"),
    ("What has a heart that doesn't beat?", "artichoke"),
    ("What can you put in a barrel to make it lighter?", "hole"),
    ("What disappears as soon as you say its name?", "silence"),
    ("What has a hand that can't hold anything?", "clock"),
    ("What can you serve but never eat?", "tennis ball"),
    ("What has a bed but never sleeps?", "river"),
    ("What can you find at the end of a rainbow?", "w"),
    ("What has a crown but no king?", "tooth"),
    ("What has a head but no hair?", "pin"),
    ("What has an eye but no head?", "needle"),
    ("What has a foot but no leg?", "ruler"),
    ("What has a life that can only be saved by taking it?", "candle"),
    ("What has a stem but no flower?", "pipe"),
    ("What has a head and a tail but no limbs?", "coin"),
    ("What has an arm but no hand?", "clock"),
    ("What can you throw but not catch?", "party"),
    ("What can you hear but not see or touch?", "voice"),
    ("What has a neck but no head and wears a cap?", "bottle"),
    ("What can you cut but never eat?", "deck of cards"),
    ("What belongs to you but other people use it more than you?", "name"),
    ("What has a riddle but no answer?", "this one"),
    ("What can be stolen but never returned?", "time"),
    ("What is so fragile that saying its name breaks it?", "silence"),
    ("What has a needle but can't sew?", "pine tree"),
    ("What has a nose but can't smell?", "teapot"),
    ("What has a wing but can't fly?", "airplane on the ground"),
    ("What has a sail but can't sail?", "windmill"),
    ("What has a bridge but no water?", "nose"),
    ("What can be opened but never closed?", "egg"),
    ("What can be measured but has no length, width, or height?", "temperature"),
    ("What can be swallowed but can also swallow you?", "pride"),
    ("What can you break by just looking at it?", "record"),
    ("What can be seen but never touched?", "star"),
    ("What can be drawn but not written?", "lottery"),
    ("What can you count on but never trust?", "fingers"),
    ("What has a top but no bottom?", "mountain"),
    ("What can be caught but never held?", "glimpse"),
    ("What has a tongue but can't taste?", "shoe"),
    ("What has a ring but no finger?", "phone"),
    ("What has a face but no body?", "clock"),
    ("What can you catch but not throw?", "cold"),
    ("What can you break even if you never pick it up?", "promise"),
    ("What can fill a room but takes up no space?", "light"),
]

TEMPLATES = ["{q}"]

# ---------------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------------

def build_data(dataset="builtin", a_len=4, q_len=28, seed=42):
    """Return (train_data, heldout_data, vocab, inv_vocab, stats)."""
    rs = random.Random(seed)

    if dataset == "builtin":
        raw = RIDDLES
        templates = TEMPLATES
    elif dataset == "kaggle":
        raw = _load_kaggle_riddles()
        templates = ["{q}"]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    stats = {"raw_rows": len(raw), "null_rows_removed": 0,
             "duplicates_removed": 0, "overlength_answers_removed": 0,
             "final_train": 0, "final_heldout": 0}

    # Normalize and filter nulls
    pairs = []
    for q, a in raw:
        nq = canonicalize_text(q)
        na = canonicalize_text(a)
        if not nq or not na:
            stats["null_rows_removed"] += 1
            continue
        pairs.append((nq, na, q, a))

    # Deduplicate by normalized question
    seen_q = set()
    unique_pairs = []
    for nq, na, orig_q, orig_a in pairs:
        if nq in seen_q:
            stats["duplicates_removed"] += 1
            continue
        seen_q.add(nq)
        unique_pairs.append((nq, na))

    # Filter by answer token length
    filtered = []
    for nq, na in unique_pairs:
        if len(tokenize(na)) > a_len:
            stats["overlength_answers_removed"] += 1
            continue
        filtered.append((nq, na))

    # Deterministic split by normalized question (SHA-256, reproducible)
    train_pairs, heldout_pairs = [], []
    for nq, na in filtered:
        bucket = int(hashlib.sha256(nq.encode()).hexdigest()[:8], 16) % 100
        if bucket < 80:
            train_pairs.append((nq, na))
        else:
            heldout_pairs.append((nq, na))

    # Build vocab from train only (questions + answers)
    train_texts = []
    for nq, na in train_pairs:
        train_texts.append(nq)
        train_texts.append(na)
    # Held-out questions are visible (they aren't answers), so include them
    for nq, na in heldout_pairs:
        train_texts.append(nq)   # question text only, not answer
    vocab = build_vocab(train_texts)
    inv_vocab = {v: k for k, v in vocab.items()}

    # Encode
    def encode_pair(pair):
        nq, na = pair
        riddle_tokens = tokenize(nq)[:q_len]
        riddle_ids = encode(riddle_tokens, vocab, q_len)
        ans_tokens = tokenize(na)[:a_len]
        ans_ids = encode(ans_tokens, vocab, a_len)
        return (riddle_ids, ans_ids)

    train_data = [encode_pair(p) for p in train_pairs]
    heldout_data = [encode_pair(p) for p in heldout_pairs]

    # Shuffle train
    rs.shuffle(train_data)

    stats["final_train"] = len(train_data)
    stats["final_heldout"] = len(heldout_data)

    # Split hash: deterministic identifier for the dataset + split
    split_material = "".join(
        f"{nq}||{na}||{int(hashlib.sha256(nq.encode()).hexdigest()[:8], 16) % 100}"
        for nq, na in filtered
    )
    stats["split_hash"] = hashlib.sha256(split_material.encode()).hexdigest()[:16]

    return train_data, heldout_data, vocab, inv_vocab, stats


def _load_kaggle_riddles():
    import kagglehub
    path = kagglehub.dataset_download(
        "prajwaldongre/riddles-a-synthetic-riddle-dataset-for-nlp"
    )
    csv_path = os.path.join(path, "Riddles.csv")
    import csv
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            q = row.get("Riddle", row.get("riddle", "")).strip()
            a = row.get("Answer", row.get("answer", "")).strip()
            if q and a:
                rows.append((q, a))
    return rows


# ---------------------------------------------------------------------------
# Dataset wrapper
# ---------------------------------------------------------------------------

class RiddleDataset(Dataset):
    def __init__(self, data, vocab_size=None):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        riddle_ids, ans_ids = self.data[idx]
        riddle_mask = [1 if i != PAD_ID else 0 for i in riddle_ids]
        ans_mask = [1 if i != PAD_ID else 0 for i in ans_ids]
        return {
            "riddle_ids": torch.tensor(riddle_ids, dtype=torch.long),
            "riddle_mask": torch.tensor(riddle_mask, dtype=torch.bool),
            "ans_ids": torch.tensor(ans_ids, dtype=torch.long),
            "ans_mask": torch.tensor(ans_mask, dtype=torch.bool),
        }


def collate_fn(batch):
    return {
        "riddle_ids": torch.stack([b["riddle_ids"] for b in batch]),
        "riddle_mask": torch.stack([b["riddle_mask"] for b in batch]),
        "ans_ids": torch.stack([b["ans_ids"] for b in batch]),
        "ans_mask": torch.stack([b["ans_mask"] for b in batch]),
    }


# ---------------------------------------------------------------------------
# Noise schedule (sqrt power-law)
# ---------------------------------------------------------------------------

class Schedule:
    def __init__(self, T, beta_min=1e-4, beta_max=0.02, device="cpu"):
        self.T = T
        beta = torch.zeros(T + 1, device=device)
        beta[0] = 0.0
        if T > 0:
            beta[1:] = beta_min + (beta_max - beta_min) * torch.sqrt(
                torch.arange(T, device=device, dtype=torch.float) / max(T - 1, 1)
            )
        alpha = torch.zeros(T + 1, device=device)
        alpha[0] = 1.0
        alpha[1:] = 1.0 - beta[1:]
        alpha_bar = torch.cumprod(alpha, dim=0)
        self.beta = beta
        self.alpha = alpha
        self.alpha_bar = alpha_bar

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        aba = self.alpha_bar[t].view(-1, 1, 1)
        return torch.sqrt(aba) * x0 + torch.sqrt(1 - aba) * noise, noise

    def q_posterior(self, x0_clamped, x_t, t):
        aba_t = self.alpha_bar[t].view(-1, 1, 1)
        aba_prev = self.alpha_bar[t - 1].view(-1, 1, 1)
        bt = self.beta[t].view(-1, 1, 1)
        at = self.alpha[t].view(-1, 1, 1)
        denom = 1 - aba_t
        coef1 = torch.sqrt(aba_prev) * bt / denom
        coef2 = torch.sqrt(at) * (1 - aba_prev) / denom
        mu = coef1 * x0_clamped + coef2 * x_t
        var = bt * (1 - aba_prev) / denom
        return mu, torch.sqrt(var)


# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------

class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        half = d_model // 2
        self.proj = nn.Sequential(
            nn.Linear(half * 2, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, t):
        half = self.proj[0].in_features // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float)
            / max(half - 1, 1)
        )
        emb = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return self.proj(emb)


class DiffusionModel(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff,
                 max_q_len, max_a_len):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.1)

        self.time_embed = SinusoidalTimestepEmbedding(d_model)
        self.pos_emb_q = nn.Parameter(torch.randn(1, max_q_len, d_model) * 0.02)
        self.pos_emb_a = nn.Parameter(torch.randn(1, max_a_len, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, activation="gelu",
            norm_first=True, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model, n_heads, d_ff, activation="gelu",
            norm_first=True, batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, n_layers)

    def encode(self, riddle_ids, riddle_mask):
        x = self.emb(riddle_ids) * math.sqrt(self.d_model)
        x = x + self.pos_emb_q[:, :riddle_ids.size(1), :]
        x = self.encoder(x, src_key_padding_mask=~riddle_mask)
        return x

    def forward(self, x_t, t, memory, riddle_mask, ans_mask):
        B, L, D = x_t.shape
        time_emb = self.time_embed(t).unsqueeze(1)
        x = x_t + time_emb + self.pos_emb_a[:, :L, :]

        x = self.decoder(
            x, memory,
            tgt_mask=None,
            tgt_key_padding_mask=~ans_mask,
            memory_key_padding_mask=~riddle_mask,
        )

        pred_x0 = x

        # Weight-tied CE logits
        logits = F.linear(pred_x0, self.emb.weight)

        # Euclidean clamping: argmin ||pred_x0 - emb_i||^2
        # = argmax (2 * pred_x0 @ emb_i - ||emb_i||^2)
        emb_norm_sq = self.emb.weight.square().sum(dim=-1)
        clamp_scores = 2 * logits - emb_norm_sq.unsqueeze(0).unsqueeze(0)

        return pred_x0, logits, clamp_scores


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _build_scheduler(optimizer, args, effective_steps, accum_steps):
    """Linear warmup to args.lr, then cosine decay to args.min_lr.
    Warmup is counted in optimizer updates (effective steps / accum_steps)."""
    n_updates = effective_steps // accum_steps
    warmup_updates = min(args.warmup_steps, n_updates)

    def lr_lambda(step):
        if step < warmup_updates:
            return 0.5 * (1 + step / max(warmup_updates, 1)) * args.lr / args.lr
        progress = (step - warmup_updates) / max(n_updates - warmup_updates, 1)
        cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
        return cosine_factor * (1 - args.min_lr / args.lr) + args.min_lr / args.lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# ---------------------------------------------------------------------------
# Checkpoint helper — bundles vocabulary metadata with model weights
# ---------------------------------------------------------------------------

def _make_checkpoint_dict(model, optimizer, args, losses=None, lrs=None, step=None,
                          heldout_em=None, scheduler_state=None, split_hash=None):
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "args": vars(args) if hasattr(args, '__dict__') else args,
        "losses": losses or [],
        "vocab": getattr(model, "vocab", None),
        "inv_vocab": getattr(model, "inv_vocab", None),
        "tokenizer_pattern": r"[a-z0-9']+",
    }
    if lrs is not None:
        ckpt["lrs"] = lrs
    if step is not None:
        ckpt["step"] = step
    if heldout_em is not None:
        ckpt["heldout_em"] = heldout_em
    if scheduler_state is not None:
        ckpt["scheduler"] = scheduler_state
    if split_hash is not None:
        ckpt["split_hash"] = split_hash
    return ckpt


def train_model(model, train_loader, heldout_loader, schedule, args, device,
                output_dir, split_hash=None):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = None
    if args.lr_schedule:
        scheduler = _build_scheduler(optimizer, args, args.steps, args.accum_steps)
        print(f"LR schedule: warmup {args.warmup_steps} updates to {args.lr}, "
              f"cosine decay to {args.min_lr}", flush=True)

    losses = []
    lrs = []
    step_times = []
    start_time = time.time()

    effective_steps = args.steps
    if args.smoke:
        effective_steps = 10

    train_iter = itertools.cycle(train_loader)

    for step in range(effective_steps):
        t0 = time.time()

        batch = next(train_iter)
        riddle_ids = batch["riddle_ids"].to(device)
        riddle_mask = batch["riddle_mask"].to(device)
        ans_ids = batch["ans_ids"].to(device)
        ans_mask = batch["ans_mask"].to(device)

        memory = model.encode(riddle_ids, riddle_mask)
        x0 = model.emb(ans_ids)
        B = ans_ids.size(0)

        t = torch.randint(1, schedule.T + 1, (B,), device=device)
        x_t, noise = schedule.q_sample(x0, t)

        pred_x0, logits, _ = model(x_t, t, memory, riddle_mask, ans_mask)

        # MSE: per-embedding-element mean over non-pad positions
        mse_per_pos = (pred_x0 - x0).pow(2).sum(dim=-1)
        mse_per_pos = mse_per_pos * ans_mask.float()
        n_active = ans_mask.float().sum()
        mse_loss = mse_per_pos.sum() / max(n_active * model.d_model, 1.0)

        # CE: ignore padding
        ce_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            ans_ids.reshape(-1),
            ignore_index=PAD_ID,
        )

        loss = mse_loss + ce_loss

        loss_val = loss.item()

        if args.accum_steps > 1:
            loss = loss / args.accum_steps

        loss.backward()

        if (step + 1) % args.accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()

        step_times.append(time.time() - t0)
        losses.append(loss_val)
        lrs.append(optimizer.param_groups[0]["lr"])

        if (step + 1) % 100 == 0:
            avg_loss = np.mean(losses[-100:])
            elapsed = time.time() - start_time
            avg_step = np.mean(step_times[-100:]) if len(step_times) >= 100 else np.mean(step_times)
            lr_now = lrs[-1]
            print(f"  step {step+1:6d}  loss {avg_loss:.4f}  lr {lr_now:.2e}  "
                  f"({elapsed:.1f}s, {avg_step:.3f}s/step)", flush=True)

        # Mid-training checkpoints
        if args.steps >= 5000 and step + 1 in (5000, 10000, 20000):
            ckpt_path = os.path.join(output_dir, f"checkpoint_step{step+1}.pt")
            torch.save(
                _make_checkpoint_dict(model, optimizer, args, losses=losses,
                                      step=step + 1, lrs=[lrs[-1]],
                                      split_hash=split_hash),
                ckpt_path,
            )
            print(f"  saved {ckpt_path}", flush=True)

    total_time = time.time() - start_time

    # Evaluate (held-out only; training eval is expensive and not needed)
    print("\n--- Training complete. Starting held-out evaluation...", flush=True)
    heldout_em, heldout_preds, heldout_details, heldout_correct, heldout_total = (
        evaluate(model, schedule, heldout_loader, args, device)
    )

    print(f"\nHeld-out EM: {heldout_em:.1f}% ({heldout_correct}/{heldout_total} correct)", flush=True)

    # Save checkpoint
    ckpt_dict = _make_checkpoint_dict(
        model, optimizer, args, losses=losses, lrs=lrs,
        heldout_em=heldout_em,
        scheduler_state=scheduler.state_dict() if scheduler is not None else None,
        split_hash=split_hash,
    )
    torch.save(ckpt_dict, os.path.join(output_dir, "checkpoint.pt"))

    # Save metrics
    loss_window = max(len(losses) // 10, 1)
    metrics = {
        "device": device.type,
        "gpu_name": (torch.cuda.get_device_name(0)
                     if torch.cuda.is_available() else "none"),
        "torch_version": torch.__version__,
        "cuda_version": (torch.version.cuda
                         if torch.cuda.is_available() else "none"),
        "python_version": sys.version,
        "dataset": args.dataset,
        "dataset_url": (
            "https://www.kaggle.com/datasets/prajwaldongre/"
            "riddles-a-synthetic-riddle-dataset-for-nlp"
            if args.dataset == "kaggle" else "builtin"
        ),
        "dataset_license": "CC0" if args.dataset == "kaggle" else "N/A",
        "command": " ".join(sys.argv),
        "args": vars(args),
        "seed": args.seed,
        "final_loss": float(np.mean(losses[-loss_window:])),
        "train_em": "skipped",
        "heldout_em": heldout_em,
        "train_total": len(train_loader.dataset),
        "heldout_total": len(heldout_loader.dataset),
        "losses": losses,
        "lrs": lrs,
        "timing_seconds": total_time,
        "batch_physical": args.batch,
        "batch_effective": args.batch * args.accum_steps,
        "accum_steps": args.accum_steps,
        "k_samples": args.k_samples,
        "tiebreak_method": "majority_vote_then_mean_log_prob",
        "vocab_source": "train_only",
    }
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    return metrics


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, schedule, loader, args, device):
    model.eval()
    correct = 0
    total = 0
    predictions = []

    total_examples = len(loader.dataset)
    details = []
    for batch_idx, batch in enumerate(loader):
        if batch_idx % 5 == 0:
            print(f"  eval {batch_idx*args.batch+1}-{min((batch_idx+1)*args.batch, total_examples)}/{total_examples}...", flush=True)
        riddle_ids = batch["riddle_ids"].to(device)
        riddle_mask = batch["riddle_mask"].to(device)
        ans_ids = batch["ans_ids"].to(device)

        memory = model.encode(riddle_ids, riddle_mask)

        for b in range(riddle_ids.size(0)):
            rid = riddle_ids[b:b+1]
            rmask = riddle_mask[b:b+1]
            aid = ans_ids[b]

            # Generate all K samples in parallel (batched)
            K = max(args.k_samples, 1)
            sample_ids_batch = run_sample(
                model, memory[b:b+1], rmask, schedule, args, device,
                batch_size=K,
            )
            samples = []
            for k in range(K):
                canon = normalize_answer(
                    decode([int(i) for i in sample_ids_batch[k].tolist() if i != PAD_ID],
                           model.inv_vocab)
                )
                lp = score_sequence(model, sample_ids_batch[k:k+1],
                                    memory[b:b+1], rmask, schedule, device)
                samples.append({"ids": sample_ids_batch[k].tolist(),
                                "canon": canon, "log_prob": lp})

            # Majority vote
            canon_texts = [s["canon"] for s in samples]
            vote_counts = Counter(canon_texts)
            max_count = max(vote_counts.values())
            tied = [c for c, n in vote_counts.items() if n == max_count]

            if len(tied) == 1:
                chosen = tied[0]
            else:
                best_lp = -float("inf")
                chosen = tied[0]
                for s in samples:
                    if s["canon"] in tied and s["log_prob"] > best_lp:
                        best_lp = s["log_prob"]
                        chosen = s["canon"]

            # Gold canonical
            gold_tokens = [int(i) for i in aid.tolist() if int(i) != PAD_ID]
            gold_canon = normalize_answer(
                decode(gold_tokens, model.inv_vocab)
            )

            if chosen == gold_canon:
                correct += 1
            total += 1

            orig_riddle = "unknown"
            try:
                riddle_tokens = rid[0].tolist()
                riddle_text = decode(
                    [i for i in riddle_tokens if i != PAD_ID],
                    model.inv_vocab
                )
            except Exception:
                riddle_text = "n/a"

            predictions.append((riddle_text, gold_canon, chosen))
            details.append({
                "riddle": riddle_text,
                "gold_canon": gold_canon,
                "chosen": chosen,
                "correct": chosen == gold_canon,
                "samples": samples,
                "vote_counts": dict(vote_counts),
                "tiebreak": "vote" if len(tied) == 1 else "log_prob",
            })

    em = 100.0 * correct / max(total, 1)
    model.train()
    return em, predictions, details, correct, total


@torch.no_grad()
def _pairwise_jaccard(canons):
    """Mean pairwise token-set Jaccard similarity among K canonical answers."""
    K = len(canons)
    if K < 2:
        return 0.0
    token_sets = [set(c.split()) for c in canons]
    total_j = 0.0
    pairs = 0
    for i in range(K):
        for j in range(i + 1, K):
            union = token_sets[i] | token_sets[j]
            if not union:
                continue
            intersection = token_sets[i] & token_sets[j]
            total_j += len(intersection) / len(union)
            pairs += 1
    return total_j / max(pairs, 1)

def compute_diversity_stats(details):
    """From details list, compute aggregate diversity metrics.
    Returns dict with mean unique candidates, mean pairwise Jaccard,
    and point-biserial correlation between unique count and binary K=1 correctness.
    """
    unique_counts = []
    pairwise_js = []
    corrects = []
    for ex in details:
        canons = [s["canon"] for s in ex["samples"]]
        unique_counts.append(len(set(canons)))
        pairwise_js.append(_pairwise_jaccard(canons))
        corrects.append(1 if ex.get("k1_correct", ex.get("correct", False)) else 0)

    n = len(unique_counts)
    mean_unique = sum(unique_counts) / max(n, 1)
    mean_jaccard = sum(pairwise_js) / max(n, 1)

    # Point-biserial: correlation between unique count and correctness
    r_pb = 0.0
    if n >= 3:
        unique_arr = np.array(unique_counts, dtype=float)
        corr_arr = np.array(corrects, dtype=float)
        if corr_arr.std() > 0 and unique_arr.std() > 0:
            r_pb = float(np.corrcoef(unique_arr, corr_arr)[0, 1])

    return {
        "n_examples": n,
        "mean_unique_candidates": float(f"{mean_unique:.3f}"),
        "mean_pairwise_jaccard": float(f"{mean_jaccard:.4f}"),
        "unique_counts": unique_counts,
        "pairwise_jaccards": pairwise_js,
        "point_biserial_r": float(f"{r_pb:.4f}"),
    }

def evaluate_both_k(model, schedule, loader, args, device):
    """Always generates K=10 samples; derives K=1 from first candidate.
    Returns (k1_em, k10_em, k1_correct, k1_total, k10_correct, k10_total,
             k1_f1, k10_f1, diversity, details).
    """
    model.eval()
    k1_correct = 0
    k10_correct = 0
    total = 0
    k1_f1_acc = 0.0
    k10_f1_acc = 0.0
    details = []

    total_examples = len(loader.dataset)
    K = 10
    for batch_idx, batch in enumerate(loader):
        if batch_idx % 5 == 0:
            print(f"  eval {batch_idx*args.batch+1}-{min((batch_idx+1)*args.batch, total_examples)}/{total_examples}...", flush=True)
        riddle_ids = batch["riddle_ids"].to(device)
        riddle_mask = batch["riddle_mask"].to(device)
        ans_ids = batch["ans_ids"].to(device)
        memory = model.encode(riddle_ids, riddle_mask)

        for b in range(riddle_ids.size(0)):
            rid = riddle_ids[b:b+1]
            rmask = riddle_mask[b:b+1]
            aid = ans_ids[b]

            # Gold canonical
            gold_tokens = [int(i) for i in aid.tolist() if int(i) != PAD_ID]
            gold_text = decode(gold_tokens, model.inv_vocab)
            gold_canon = normalize_answer(gold_text)
            gold_tokens_norm = gold_canon.split()

            # Generate K=10 samples in parallel
            sample_ids_batch = run_sample(
                model, memory[b:b+1], rmask, schedule, args, device,
                batch_size=K,
            )
            samples = []
            for k in range(K):
                dec = decode([int(i) for i in sample_ids_batch[k].tolist() if i != PAD_ID],
                             model.inv_vocab)
                canon = normalize_answer(dec)
                lp = score_sequence(model, sample_ids_batch[k:k+1],
                                    memory[b:b+1], rmask, schedule, device)
                samples.append({"ids": sample_ids_batch[k].tolist(),
                                "raw": dec, "canon": canon, "log_prob": lp})

            # K=1: first sample only
            k1_pred = samples[0]["canon"]
            k1_tokens = k1_pred.split()
            if k1_pred == gold_canon:
                k1_correct += 1

            # K=1 token F1
            common = Counter(k1_tokens) & Counter(gold_tokens_norm)
            tp = sum(common.values())
            prec = tp / max(len(k1_tokens), 1)
            rec = tp / max(len(gold_tokens_norm), 1)
            k1_f1_acc += 2 * prec * rec / max(prec + rec, 1e-8)

            # K=10: majority vote with log-prob tiebreak
            canon_texts = [s["canon"] for s in samples]
            vote_counts = Counter(canon_texts)
            max_count = max(vote_counts.values())
            tied = [c for c, n in vote_counts.items() if n == max_count]

            if len(tied) == 1:
                k10_pred = tied[0]
                k10_tiebreak = "vote"
            else:
                best_lp = -float("inf")
                k10_pred = tied[0]
                k10_tiebreak = "log_prob"
                for s in samples:
                    if s["canon"] in tied and s["log_prob"] > best_lp:
                        best_lp = s["log_prob"]
                        k10_pred = s["canon"]

            if k10_pred == gold_canon:
                k10_correct += 1

            # K=10 token F1
            k10_tokens = k10_pred.split()
            common10 = Counter(k10_tokens) & Counter(gold_tokens_norm)
            tp10 = sum(common10.values())
            prec10 = tp10 / max(len(k10_tokens), 1)
            rec10 = tp10 / max(len(gold_tokens_norm), 1)
            k10_f1_acc += 2 * prec10 * rec10 / max(prec10 + rec10, 1e-8)

            total += 1

            riddle_text = "n/a"
            try:
                riddle_tokens = rid[0].tolist()
                riddle_text = decode(
                    [i for i in riddle_tokens if i != PAD_ID],
                    model.inv_vocab
                )
            except Exception:
                pass

            # Diversity metrics for this example
            canons = [s["canon"] for s in samples]
            unique_candidates = len(set(canons))
            pairwise_jaccard = _pairwise_jaccard(canons)

            details.append({
                "riddle": riddle_text,
                "gold": gold_text,
                "gold_canon": gold_canon,
                "k1_pred": k1_pred,
                "k1_correct": k1_pred == gold_canon,
                "k10_pred": k10_pred,
                "k10_correct": k10_pred == gold_canon,
                "k10_tiebreak": k10_tiebreak,
                "samples": samples,
                "vote_counts": dict(vote_counts),
                "unique_candidates": unique_candidates,
                "pairwise_jaccard": pairwise_jaccard,
            })

    k1_em = 100.0 * k1_correct / max(total, 1)
    k10_em = 100.0 * k10_correct / max(total, 1)
    k1_f1 = k1_f1_acc / max(total, 1)
    k10_f1 = k10_f1_acc / max(total, 1)
    diversity = compute_diversity_stats(details)
    model.train()
    return (k1_em, k10_em, k1_correct, k10_correct, total,
            k1_f1, k10_f1, diversity, details)


_sample_call_count = 0

@torch.no_grad()
def run_sample(model, memory, riddle_mask, schedule, args, device,
               batch_size=1):
    """Generate batch_size samples in parallel from the same riddle."""
    global _sample_call_count
    _sample_call_count += 1
    B = batch_size
    L = args.a_len
    x_t = torch.randn(B, L, model.d_model, device=device)

    # Expand memory and riddle_mask to batch_size
    mem = memory.expand(B, -1, -1).contiguous()
    rmask = riddle_mask.expand(B, -1).contiguous()

    for t in range(schedule.T, 0, -1):
        if _sample_call_count <= 2 and (t == schedule.T or t == schedule.T // 2 or t == 1):
            print(f"    sampling step {t}/{schedule.T} (B={B}, call #{_sample_call_count})", flush=True)
        tt = torch.full((B,), t, device=device, dtype=torch.long)
        ans_mask = torch.ones(B, L, dtype=torch.bool, device=device)

        _, _, clamp_scores = model(x_t, tt, mem, rmask, ans_mask)
        token_ids = clamp_scores.argmax(dim=-1)
        x0_clamped = model.emb(token_ids)

        if t > 1:
            mu, sigma = schedule.q_posterior(x0_clamped, x_t, tt)
            noise = torch.randn_like(mu)
            x_t = mu + sigma * noise
        else:
            x_t = x0_clamped

    return token_ids


@torch.no_grad()
def score_sequence(model, token_ids, memory, riddle_mask, schedule, device):
    """Mean log-prob via denoiser at t=0 (deterministic heuristic)."""
    B, L = token_ids.shape
    x0 = model.emb(token_ids)
    t = torch.zeros(B, device=device, dtype=torch.long)
    ans_mask = torch.ones(B, L, dtype=torch.bool, device=device)
    _, logits, _ = model(x0, t, memory, riddle_mask, ans_mask)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    non_pad = (token_ids != PAD_ID)
    lp = tok_lp[non_pad].mean() if non_pad.any() else torch.tensor(
        -float("inf"), device=device
    )
    return lp.item()


# ---------------------------------------------------------------------------
# Diagnostic helpers
# ---------------------------------------------------------------------------

def masked_token_accuracy(pred_ids, target_ids, pad_id=PAD_ID):
    """Token accuracy over non-pad positions only."""
    mask = target_ids != pad_id
    if mask.sum() == 0:
        return 0.0
    correct = ((pred_ids == target_ids) & mask).sum().item()
    return correct / mask.sum().item()


def fixed_position_accuracy(pred_ids, target_ids):
    """Token accuracy over all L positions (penalizes extra tokens)."""
    if target_ids.numel() == 0:
        return 0.0
    return (pred_ids == target_ids).sum().item() / target_ids.numel()


def fixed_length_exact_match(pred_ids, target_ids):
    return 1.0 if (pred_ids == target_ids).all().item() else 0.0


def token_f1(pred_tokens, gold_tokens):
    if not gold_tokens and not pred_tokens:
        return 1.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    tp = sum(common.values())
    prec = tp / max(len(pred_tokens), 1)
    rec = tp / max(len(gold_tokens), 1)
    return 2 * prec * rec / max(prec + rec, 1e-8)


def embed_mse(pred_x0, x0, mask, d_model):
    """MSE matching training definition exactly."""
    squared = (pred_x0 - x0).square().sum(dim=-1)
    masked = squared * mask.float()
    n_active = mask.float().sum()
    return masked.sum() / max(n_active * d_model, 1.0)


# ---------------------------------------------------------------------------
# Single-riddle prediction + interactive REPL
# ---------------------------------------------------------------------------

def _load_checkpoint_and_rebuild(ckpt_path, device):
    """Load checkpoint, validate vocab, rebuild model and schedule.

    Returns (model, schedule, ckpt).  Only needs the checkpoint — no dataset.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    if isinstance(ckpt_args, argparse.Namespace):
        ckpt_args = vars(ckpt_args)

    # Validate vocabulary metadata
    vocab = ckpt.get("vocab")
    inv_vocab = ckpt.get("inv_vocab")
    if vocab is None or inv_vocab is None:
        print(
            "ERROR: checkpoint is missing vocabulary metadata ('vocab' / 'inv_vocab').\n"
            "  Run the migration tool first:\n"
            "    python3 migrate_checkpoint.py <checkpoint.pt>\n"
            "  Or use --vocab-file <vocab.json> to supply vocabulary separately.",
            flush=True,
        )
        sys.exit(1)

    # Check tokenizer pattern
    saved_pattern = ckpt.get("tokenizer_pattern", r"[a-z0-9']+")
    current_pattern = r"[a-z0-9']+"
    if saved_pattern != current_pattern:
        print(f"WARNING: checkpoint tokenizer pattern '{saved_pattern}' "
              f"differs from current '{current_pattern}'", flush=True)

    # Rebuild schedule using checkpoint T
    ckpt_T = ckpt_args.get("T", 200)
    schedule = Schedule(ckpt_T, device=device)

    # Rebuild model from checkpoint args
    model = DiffusionModel(
        vocab_size=len(vocab),
        d_model=ckpt_args.get("d_model", 256),
        n_layers=ckpt_args.get("layers", 4),
        n_heads=ckpt_args.get("n_heads", 4),
        d_ff=ckpt_args.get("d_ff", ckpt_args.get("d_model", 256) * 4),
        max_q_len=ckpt_args.get("q_len", 28),
        max_a_len=ckpt_args.get("a_len", 4),
    ).to(device)
    model.vocab = vocab
    model.inv_vocab = inv_vocab

    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if missing or unexpected:
        print(f"  state_dict: {len(missing)} missing keys, "
              f"{len(unexpected)} unexpected keys", flush=True)

    print(f"Checkpoint loaded: {os.path.basename(ckpt_path)} — "
          f"vocab={len(vocab)}, T={ckpt_T}, "
          f"d_model={model.d_model}, layers={ckpt_args.get('layers')}",
          flush=True)
    return model, schedule, ckpt


def predict_single_riddle(model, schedule, riddle_text, args, device, K=1):
    """Tokenize, encode, sample, and return (answer_text, score, extra_info)."""
    vocab = model.vocab
    inv_vocab = model.inv_vocab

    # Tokenize
    tokens = tokenize(riddle_text)[:args.q_len]
    truncated = len(tokenize(riddle_text)) > args.q_len
    oov_count = sum(1 for t in tokens if t not in vocab)
    oov_tokens = [t for t in tokens if t not in vocab]

    # Encode
    riddle_ids = encode(tokens, vocab, args.q_len)
    riddle_tensor = torch.tensor([riddle_ids], device=device)
    riddle_mask = torch.ones(1, args.q_len, dtype=torch.bool, device=device)
    if truncated:
        riddle_mask[0, args.q_len:] = False

    # Encode + generate
    t0 = time.time()
    memory = model.encode(riddle_tensor, riddle_mask)
    sample_ids = run_sample(model, memory, riddle_mask, schedule, args, device,
                            batch_size=K)
    elapsed = time.time() - t0

    # Decode candidates
    candidates = []
    for k in range(K):
        ids = sample_ids[k]
        canon = normalize_answer(
            decode([int(i) for i in ids.tolist() if i != PAD_ID], inv_vocab)
        )
        score = score_sequence(model, ids.unsqueeze(0), memory, riddle_mask,
                               schedule, device)
        candidates.append({"text": canon, "score": score})

    # Majority vote
    from collections import Counter
    vote_counts = Counter(c["text"] for c in candidates)
    max_count = max(vote_counts.values())
    tied = [c for c, n in vote_counts.items() if n == max_count]

    if len(tied) == 1:
        chosen_text = tied[0]
    else:
        best_score = -float("inf")
        chosen_text = tied[0]
        for c in candidates:
            if c["text"] in tied and c["score"] > best_score:
                best_score = c["score"]
                chosen_text = c["text"]

    chosen_score = max(c["score"] for c in candidates if c["text"] == chosen_text)

    return chosen_text, chosen_score, {
        "candidates": candidates,
        "vote_counts": dict(vote_counts),
        "elapsed": elapsed,
        "oov_count": oov_count,
        "oov_tokens": oov_tokens,
        "truncated": truncated,
        "device": device.type,
        "seed": args.seed,
    }


def predict_and_print(model, schedule, riddle_text, args, device):
    """Run prediction and print formatted output."""
    K = max(args.k_samples, 1)
    chosen_text, chosen_score, info = predict_single_riddle(
        model, schedule, riddle_text, args, device, K=K,
    )

    tokens = tokenize(riddle_text)
    n_tokens = len(tokens)

    print(f"Riddle:     {riddle_text}", flush=True)
    print(f"Predicted:  {chosen_text}", flush=True)
    print(f"Seed:       {args.seed}", flush=True)
    print(f"Device:     {info['device']}", flush=True)
    print(f"Time:       {info['elapsed']:.1f}s", flush=True)
    if info["oov_count"] > 0:
        print(f"OOV rate:   {info['oov_count']}/{n_tokens} tokens — "
              f"UNK tokens will degrade quality", flush=True)
        if info["oov_tokens"]:
            print(f"OOV tokens: {', '.join(info['oov_tokens'])}", flush=True)
    else:
        print(f"OOV rate:   0/{n_tokens} tokens", flush=True)
    if info["truncated"]:
        print(f"TRUNCATED:  input exceeds {args.q_len}-token maximum; "
              f"question was truncated", flush=True)
    print(f"Heuristic mean token log-score: {chosen_score:.4f} (uncalibrated)",
          flush=True)

    if K > 1:
        print(f"Candidates (K={K}):", flush=True)
        seen = set()
        votes_shown = set()
        for c in info["candidates"]:
            if c["text"] not in seen:
                seen.add(c["text"])
                votes = info["vote_counts"].get(c["text"], 0)
                print(f"  {c['text']:<20} ({votes} votes, best lp={c['score']:.4f})",
                      flush=True)

    return chosen_text


def interactive_repl(model, schedule, args, device):
    """Interactive REPL: type a riddle, get a prediction."""
    print("\nInteractive mode. Type a riddle or 'quit' to exit.\n", flush=True)
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in ("quit", "exit", "q"):
            break
        predict_and_print(model, schedule, text, args, device)
        print(flush=True)


def select_diagnostic_timesteps(schedule, common_targets=None):
    """Return list of (t, alpha_bar, log_snr) for selected timesteps.
    
    Selects the timestep whose alpha_bar is closest to each target,
    then appends the terminal timestep (schedule.T) explicitly.
    """
    if common_targets is None:
        common_targets = [0.999, 0.95, 0.8, 0.6, 0.4, 0.2, 0.1]
    ab = schedule.alpha_bar[1:]
    selected = []
    found_t = set()
    for target in common_targets:
        diffs = (ab - target).abs()
        t = int(diffs.argmin().item()) + 1
        if t in found_t:
            continue
        found_t.add(t)
        a = float(ab[t - 1].item())
        snr = a / max(1.0 - a, 1e-30)
        selected.append({
            "t": t,
            "t_over_T": t / schedule.T,
            "alpha_bar": a,
            "log_snr": float(math.log(snr)),
        })
    # Always add terminal if not already included
    if schedule.T not in found_t:
        a = float(ab[schedule.T - 1].item())
        snr = a / max(1.0 - a, 1e-30)
        selected.append({
            "t": schedule.T,
            "t_over_T": 1.0,
            "alpha_bar": a,
            "log_snr": float(math.log(snr)),
        })
    selected.sort(key=lambda x: x["t"])
    return selected


# ---------------------------------------------------------------------------
# Combined sampling + state capture
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_and_capture(model, memory, riddle_mask, schedule, args, device,
                        capture_ts=None, batch_size=1, init_noise=None):
    """Generate batch_size samples in parallel, capturing x_t at requested timesteps.
    
    Returns (token_ids, captured_dict) where captured_dict[t] = x_t tensor.
    Captures x_t BEFORE the denoising step (the model input at that t).
    """
    B = batch_size
    L = args.a_len
    if init_noise is not None:
        x_t = init_noise.clone()
    else:
        x_t = torch.randn(B, L, model.d_model, device=device)

    mem = memory.expand(B, -1, -1).contiguous()
    rmask = riddle_mask.expand(B, -1).contiguous()

    cap_set = set(capture_ts) if capture_ts is not None else set()
    captured = {}

    for t in range(schedule.T, 0, -1):
        if t in cap_set:
            captured[t] = x_t.detach().clone()

        tt = torch.full((B,), t, device=device, dtype=torch.long)
        ans_mask = torch.ones(B, L, dtype=torch.bool, device=device)

        _, _, clamp_scores = model(x_t, tt, mem, rmask, ans_mask)
        token_ids = clamp_scores.argmax(dim=-1)
        x0_clamped = model.emb(token_ids)

        if t > 1:
            mu, sigma = schedule.q_posterior(x0_clamped, x_t, tt)
            noise = torch.randn_like(mu)
            x_t = mu + sigma * noise
        else:
            x_t = x0_clamped

    return token_ids, captured


# ---------------------------------------------------------------------------
# Diagnostic 1: Oracle timestep grid
# ---------------------------------------------------------------------------

@torch.no_grad()
def diagnostic_timestep_grid(model, schedule, loader, args, device, n_draws=5):
    """Evaluate model on x_t ~ q(x_t | x_0) at grid timesteps.
    
    For each (t, example, draw): measure token accuracy, CE, MSE, F1.
    Returns list of per-timestep aggregate results.
    """
    timesteps = args.diag_timesteps
    model.eval()

    # Precompute embedding norms for raw-x_t nearest-neighbor baseline
    emb_weight = model.emb.weight  # (V, D)
    emb_norm_sq = emb_weight.square().sum(dim=-1)  # (V,)

    per_t = {t: {"ex_data": []} for t in timesteps}
    ex_counter = 0
    total_ex = len(loader.dataset)

    for batch in loader:
        riddle_ids = batch["riddle_ids"].to(device)
        riddle_mask = batch["riddle_mask"].to(device)
        ans_ids = batch["ans_ids"].to(device)
        ans_mask = batch["ans_mask"].to(device)
        memory = model.encode(riddle_ids, riddle_mask)
        x0 = model.emb(ans_ids)
        B = riddle_ids.size(0)

        for t in timesteps:
            tt = torch.full((B * n_draws,), t, device=device)
            x0_exp = x0.repeat_interleave(n_draws, dim=0)
            aid_exp = ans_ids.repeat_interleave(n_draws, dim=0)
            amask_exp = ans_mask.repeat_interleave(n_draws, dim=0)
            mem_exp = memory.repeat_interleave(n_draws, dim=0)
            rmask_exp = riddle_mask.repeat_interleave(n_draws, dim=0)

            x_t, _ = schedule.q_sample(x0_exp, tt)
            pred_x0, logits, _ = model(x_t, tt, mem_exp, rmask_exp, amask_exp)
            pred_ids = logits.argmax(dim=-1)

            # Raw-x_t nearest-neighbor baseline: clamp x_t directly
            raw_scores = 2.0 * F.linear(x_t, emb_weight) - emb_norm_sq.unsqueeze(0).unsqueeze(0)
            raw_pred_ids = raw_scores.argmax(dim=-1)

            for b in range(B):
                dm = {"tok_acc": [], "fpa": [], "flem": [], "ce": [], "mse": [], "f1": [],
                      "raw_tok_acc": [], "raw_fpa": [], "raw_flem": [], "raw_f1": []}
                for d in range(n_draws):
                    idx = b * n_draws + d
                    pid = pred_ids[idx]
                    rpid = raw_pred_ids[idx]
                    aid = aid_exp[idx]
                    am = amask_exp[idx]
                    gold_toks = [int(i) for i in aid.tolist() if i != int(PAD_ID)]
                    dm["tok_acc"].append(masked_token_accuracy(pid, aid))
                    dm["raw_tok_acc"].append(masked_token_accuracy(rpid, aid))
                    dm["fpa"].append(fixed_position_accuracy(pid, aid))
                    dm["raw_fpa"].append(fixed_position_accuracy(rpid, aid))
                    dm["flem"].append(fixed_length_exact_match(pid, aid))
                    dm["raw_flem"].append(fixed_length_exact_match(rpid, aid))
                    lg_slice = logits[idx:idx+1]
                    dm["ce"].append(
                        F.cross_entropy(
                            lg_slice.reshape(-1, lg_slice.size(-1)),
                            aid.unsqueeze(0).reshape(-1),
                            ignore_index=int(PAD_ID),
                            reduction="mean",
                        ).item()
                    )
                    dm["mse"].append(
                        embed_mse(pred_x0[idx:idx+1], x0_exp[idx:idx+1],
                                  am.unsqueeze(0), model.d_model).item()
                    )
                    pred_toks = [int(i) for i in pid.tolist() if i != int(PAD_ID)]
                    dm["f1"].append(token_f1(pred_toks, gold_toks))
                    raw_toks = [int(i) for i in rpid.tolist() if i != int(PAD_ID)]
                    dm["raw_f1"].append(token_f1(raw_toks, gold_toks))

                per_t[t]["ex_data"].append(
                    {m: float(np.mean(vals)) for m, vals in dm.items()}
                )

        ex_counter += B
        print(f"  [diag 1] oracle grid: {ex_counter}/{total_ex}", flush=True)

    results = []
    for t in timesteps:
        ex_data = per_t[t]["ex_data"]
        row = {
            "t": t,
            "t_over_T": float(t) / schedule.T,
            "alpha_bar": float(schedule.alpha_bar[t].item()),
            "log_snr": float(math.log(
                schedule.alpha_bar[t].item() / max(1.0 - schedule.alpha_bar[t].item(), 1e-30)
            )),
            "n_examples": len(ex_data),
        }
        for metric in ["tok_acc", "fpa", "flem", "ce", "mse", "f1",
                       "raw_tok_acc", "raw_fpa", "raw_flem", "raw_f1"]:
            vals = [d[metric] for d in ex_data]
            row[f"{metric}_mean"] = float(np.mean(vals))
            row[f"{metric}_std"] = float(np.std(vals))
        results.append(row)

    model.train()
    return results


# ---------------------------------------------------------------------------
# Diagnostic 2+3: Decoding modes + state accuracy (combined run)
# ---------------------------------------------------------------------------

@torch.no_grad()
def diagnostic_decoding_and_states(model, schedule, loader, args, device, n_draws=3):
    """Compare A=full chain, B=pure-noise one-shot, C=gold-corrupted one-shot.
    Captures intermediate states from chain A for free-running vs oracle comparison.
    """
    timesteps = args.diag_timesteps
    model.eval()

    ex_results = []
    ex_counter = 0
    total_ex = len(loader.dataset)
    V = model.vocab_size

    for batch in loader:
        riddle_ids = batch["riddle_ids"].to(device)
        riddle_mask = batch["riddle_mask"].to(device)
        ans_ids = batch["ans_ids"].to(device)
        ans_mask = batch["ans_mask"].to(device)
        memory = model.encode(riddle_ids, riddle_mask)
        x0 = model.emb(ans_ids)
        B = riddle_ids.size(0)

        for b in range(B):
            rid = riddle_ids[b:b+1]
            rmask = riddle_mask[b:b+1]
            aid = ans_ids[b]
            amask = ans_mask[b:b+1]
            x0b = x0[b:b+1]
            memb = memory[b:b+1]

            gold_tokens = [int(i) for i in aid.tolist() if int(i) != PAD_ID]
            gold_canon = normalize_answer(decode(gold_tokens, model.inv_vocab))
            gold_toks_norm = gold_canon.split()

            # RNG for reproducible draws
            base_seed = hash((args.seed, ex_counter)) & 0x7FFFFFFF

            for draw in range(n_draws):
                torch.manual_seed(base_seed + draw * 31)
                noise_T = torch.randn(1, args.a_len, model.d_model, device=device)

                # --- Condition A: Full chain with capture ---
                tok_ids_A, captured = sample_and_capture(
                    model, memb, rmask, schedule, args, device,
                    capture_ts=timesteps, batch_size=1, init_noise=noise_T,
                )
                dec_A = decode(
                    [int(i) for i in tok_ids_A[0].tolist() if i != PAD_ID],
                    model.inv_vocab,
                )
                canon_A = normalize_answer(dec_A)
                toks_A = [int(i) for i in tok_ids_A[0].tolist() if i != PAD_ID]

                # --- Condition B: Pure-noise one-shot at t=T ---
                tt_T = torch.full((1,), schedule.T, device=device, dtype=torch.long)
                ans_mask_full = torch.ones(1, args.a_len, dtype=torch.bool, device=device)
                _, _, cs_B = model(noise_T, tt_T, memb, rmask, ans_mask_full)
                tok_ids_B = cs_B.argmax(dim=-1)
                dec_B = decode(
                    [int(i) for i in tok_ids_B[0].tolist() if i != PAD_ID],
                    model.inv_vocab,
                )
                canon_B = normalize_answer(dec_B)
                toks_B = [int(i) for i in tok_ids_B[0].tolist() if i != PAD_ID]

                # --- Condition C: Gold-corrupted one-shot at t=T ---
                x_T_cor, _ = schedule.q_sample(x0b, tt_T)
                _, _, cs_C = model(x_T_cor, tt_T, memb, rmask, ans_mask_full)
                tok_ids_C = cs_C.argmax(dim=-1)
                dec_C = decode(
                    [int(i) for i in tok_ids_C[0].tolist() if i != PAD_ID],
                    model.inv_vocab,
                )
                canon_C = normalize_answer(dec_C)
                toks_C = [int(i) for i in tok_ids_C[0].tolist() if i != PAD_ID]

                # --- State accuracy: Oracle vs Free-running ---
                state_rows = []
                for tinfo in timesteps:
                    t_val = tinfo if isinstance(tinfo, int) else tinfo["t"]
                    tt = torch.full((1,), t_val, device=device, dtype=torch.long)

                    # Oracle: sample from q(x_t | x_0)
                    x_t_oracle, _ = schedule.q_sample(
                        x0b, tt, noise=torch.randn_like(x0b)
                    )
                    _, _, cs_or = model(x_t_oracle, tt, memb, rmask, ans_mask_full)
                    pid_or = cs_or.argmax(dim=-1)

                    state_row = {
                        "t": t_val,
                        "t_over_T": float(t_val) / schedule.T,
                        "alpha_bar": float(schedule.alpha_bar[t_val].item()),
                        "log_snr": float(math.log(
                            schedule.alpha_bar[t_val].item() / max(1.0 - schedule.alpha_bar[t_val].item(), 1e-30)
                        )),
                        "oracle_tok_acc": masked_token_accuracy(pid_or[0], aid),
                        "oracle_flem": fixed_length_exact_match(pid_or[0], aid),
                    }

                    # Free-running: from captured chain state
                    if t_val in captured:
                        x_t_free = captured[t_val]
                        _, _, cs_fr = model(x_t_free, tt, memb, rmask, ans_mask_full)
                        pid_fr = cs_fr.argmax(dim=-1)
                        state_row["free_tok_acc"] = masked_token_accuracy(pid_fr[0], aid)
                        state_row["free_flem"] = fixed_length_exact_match(pid_fr[0], aid)
                    else:
                        state_row["free_tok_acc"] = None
                        state_row["free_flem"] = None

                    state_rows.append(state_row)

                ex_results.append({
                    "example_idx": ex_counter,
                    "draw": draw,
                    "gold_canon": gold_canon,
                    "gold_tokens": gold_tokens,
                    "conditions": {
                        "A": {"canon": canon_A, "em": 1.0 if canon_A == gold_canon else 0.0,
                              "f1": token_f1(toks_A, gold_tokens)},
                        "B": {"canon": canon_B, "em": 1.0 if canon_B == gold_canon else 0.0,
                              "f1": token_f1(toks_B, gold_tokens)},
                        "C": {"canon": canon_C, "em": 1.0 if canon_C == gold_canon else 0.0,
                              "f1": token_f1(toks_C, gold_tokens)},
                    },
                    "state_accuracy": state_rows,
                })

            ex_counter += 1
            if ex_counter % 5 == 0:
                print(f"  [diag 2+3] {ex_counter}/{total_ex} (x{n_draws} draws)", flush=True)

    # --- Aggregate decoding modes ---
    cond_keys = ["A", "B", "C"]
    cond_agg = {k: {"em": [], "f1": []} for k in cond_keys}
    for ex in ex_results:
        for k in cond_keys:
            cond_agg[k]["em"].append(ex["conditions"][k]["em"])
            cond_agg[k]["f1"].append(ex["conditions"][k]["f1"])

    decoding_results = {}
    for k in cond_keys:
        ems = cond_agg[k]["em"]
        f1s = cond_agg[k]["f1"]
        decoding_results[k] = {
            "em_mean": float(np.mean(ems)),
            "em_std": float(np.std(ems)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)),
        }

    # --- Aggregate state accuracy ---
    state_by_t = {}
    for ex in ex_results:
        for sr in ex["state_accuracy"]:
            t_val = sr["t"]
            if t_val not in state_by_t:
                state_by_t[t_val] = {
                    "oracle_tok_acc": [], "oracle_flem": [],
                    "free_tok_acc": [], "free_flem": [],
                }
            state_by_t[t_val]["oracle_tok_acc"].append(sr["oracle_tok_acc"])
            state_by_t[t_val]["oracle_flem"].append(sr["oracle_flem"])
            if sr["free_tok_acc"] is not None:
                state_by_t[t_val]["free_tok_acc"].append(sr["free_tok_acc"])
                state_by_t[t_val]["free_flem"].append(sr["free_flem"])

    state_results = []
    for t_val in sorted(state_by_t.keys()):
        d = state_by_t[t_val]
        ab = float(schedule.alpha_bar[t_val].item())
        row = {
            "t": t_val,
            "t_over_T": float(t_val) / schedule.T,
            "alpha_bar": ab,
            "log_snr": float(math.log(ab / max(1.0 - ab, 1e-30))),
            "n_measurements": len(d["oracle_tok_acc"]),
        }
        for prefix in ["oracle", "free"]:
            for metric in ["tok_acc", "flem"]:
                vals = d[f"{prefix}_{metric}"]
                if vals:
                    row[f"{prefix}_{metric}_mean"] = float(np.mean(vals))
                    row[f"{prefix}_{metric}_std"] = float(np.std(vals))
                else:
                    row[f"{prefix}_{metric}_mean"] = None
                    row[f"{prefix}_{metric}_std"] = None
        state_results.append(row)

    model.train()
    return decoding_results, state_results, ex_results


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def save_timestep_table(results_list, filename):
    """Save a human-readable CSV of per-timestep results."""
    import csv
    if not results_list:
        return
    fieldnames = list(results_list[0].keys())
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_list)


def run_diagnostics(model, schedule, train_loader_subset, heldout_loader,
                    args, device, checkpoint_label):
    """Run all four diagnostic analyses and save results."""
    output_dir = os.path.join("output", "diagnostics", checkpoint_label)
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "diagnostic_stdout.log")
    log_file = open(log_path, "w")
    def diag_print(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    diag_print(f"=== Diagnostics for {checkpoint_label} ===")
    diag_print(f"Device: {device}, Model params: {sum(p.numel() for p in model.parameters()):,}")
    diag_print(f"Schedule: T={schedule.T}, d_model={model.d_model}")
    diag_print(f"Timesteps: {args.diag_timesteps}")
    diag_print(f"Timestep info:")
    for t in args.diag_timesteps:
        ab = schedule.alpha_bar[t].item()
        diag_print(f"  t={t:3d}, t/T={t/schedule.T:.3f}, "
                   f"alpha_bar={ab:.6f}, "
                   f"log_snr={math.log(ab/max(1-ab,1e-30)):.2f}")

    # Diagnostic 1: Oracle timestep grid
    start = time.time()
    diag_print("\n--- Diagnostic 1: Oracle timestep grid (held-out) ---")
    grid_results = diagnostic_timestep_grid(
        model, schedule, heldout_loader, args, device, n_draws=5,
    )
    save_timestep_table(grid_results, os.path.join(output_dir, "timestep_grid.csv"))
    # Save JSON
    with open(os.path.join(output_dir, "timestep_grid.json"), "w") as f:
        json.dump(grid_results, f, indent=2, ensure_ascii=False)
    diag_print(f"  Done in {time.time() - start:.1f}s")
    for row in grid_results:
        diag_print(f"  t={row['t']:3d} ᾱ={row['alpha_bar']:.4f} "
                   f"tok_acc={row['tok_acc_mean']:.4f}±{row['tok_acc_std']:.4f} "
                   f"raw_tok={row['raw_tok_acc_mean']:.4f}±{row['raw_tok_acc_std']:.4f} "
                   f"flem={row['flem_mean']:.4f}±{row['flem_std']:.4f} "
                   f"ce={row['ce_mean']:.4f}±{row['ce_std']:.4f} "
                   f"mse={row['mse_mean']:.6f}±{row['mse_std']:.6f}")

    # Diagnostic 2+3: Decoding modes + state accuracy
    start = time.time()
    diag_print("\n--- Diagnostic 2+3: Decoding modes + state accuracy (held-out) ---")
    decoding_results, state_results, _ = diagnostic_decoding_and_states(
        model, schedule, heldout_loader, args, device, n_draws=args.diag_draws,
    )
    with open(os.path.join(output_dir, "decoding_modes.json"), "w") as f:
        json.dump(decoding_results, f, indent=2, ensure_ascii=False)
    save_timestep_table(state_results, os.path.join(output_dir, "state_accuracy.csv"))
    with open(os.path.join(output_dir, "state_accuracy.json"), "w") as f:
        json.dump(state_results, f, indent=2, ensure_ascii=False)
    diag_print(f"  Done in {time.time() - start:.1f}s")
    for k, v in decoding_results.items():
        label = {"A": "Full chain", "B": "Pure noise 1-shot", "C": "Gold-corrupted 1-shot"}[k]
        diag_print(f"  Cond {k} ({label}): EM={v['em_mean']*100:.1f}%±{v['em_std']*100:.1f} "
                   f"F1={v['f1_mean']:.4f}±{v['f1_std']:.4f}")
    diag_print("  State accuracy (oracle vs free-running):")
    for row in state_results[:8]:
        ota = row.get("oracle_tok_acc_mean", None)
        fta = row.get("free_tok_acc_mean", None)
        ota_s = f"{ota:.4f}" if ota is not None else "N/A"
        fta_s = f"{fta:.4f}" if fta is not None else "N/A"
        diag_print(f"    t={row['t']:3d} ᾱ={row['alpha_bar']:.4f} "
                   f"oracle_tok={ota_s} free_tok={fta_s}")

    # Combined results
    combined = {
        "checkpoint_label": checkpoint_label,
        "T": schedule.T,
        "d_model": model.d_model,
        "n_layers": args.layers if hasattr(args, 'layers') else None,
        "alpha_bar_T": float(schedule.alpha_bar[schedule.T].item()),
        "timestep_grid": grid_results,
        "decoding_modes": decoding_results,
        "state_accuracy": state_results,
    }
    with open(os.path.join(output_dir, "diagnostic_results.json"), "w") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    diag_print(f"\nAll results saved to {output_dir}/")

    log_file.close()
    return combined


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dataset", choices=["builtin", "kaggle"],
                        default="builtin")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--T", type=int, default=200)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--a-len", type=int, default=4)
    parser.add_argument("--q-len", type=int, default=28)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k-samples", type=int, default=1)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint.pt for --eval-only, --diagnostic, --predict, or --interactive")
    parser.add_argument("--lr-schedule", action="store_true",
                        help="Enable linear warmup + cosine decay LR schedule")
    parser.add_argument("--warmup-steps", type=int, default=500,
                        help="Number of warmup optimizer steps (counted in optimizer updates)")
    parser.add_argument("--min-lr", type=float, default=1e-5,
                        help="Minimum LR for cosine decay")

    # Mutually exclusive evaluation modes
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eval-only", action="store_true",
                      help="Load checkpoint and evaluate at K=1 and K=10")
    mode.add_argument("--diagnostic", action="store_true",
                      help="Run diagnostic analyses on a checkpoint")
    mode.add_argument("--predict", type=str, default=None, metavar="RIDDLE",
                      help="Predict answer for a single riddle using a loaded checkpoint")
    mode.add_argument("--interactive", action="store_true",
                      help="Interactive REPL mode for live riddle prediction")

    parser.add_argument("--diag-draws", type=int, default=3,
                        help="Number of draws for decoding/state diagnostics")
    args = parser.parse_args()

    if args.d_ff is None:
        args.d_ff = args.d_model * 4

    if args.smoke:
        args.d_model = 64
        args.layers = 2
        args.T = 50
        args.steps = 10
        args.batch = 8
        args.n_heads = 2
        args.d_ff = 256

    # Output directory (not used for predict/interactive — those skip training)
    if not args.predict and not args.interactive:
        if args.smoke:
            phase_name = "smoke"
        elif args.lr_schedule:
            phase_name = f"phase_{args.dataset}_scheduled"
        else:
            phase_name = f"phase_{args.dataset}_k{args.k_samples}"
        output_dir = os.path.join("output", phase_name)
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
    else:
        output_dir = None

    # Device: CUDA > MPS > CPU
    device = torch.device("cpu")
    if torch.cuda.is_available():
        try:
            _test = torch.zeros(1, device="cuda")
            del _test
            device = torch.device("cuda")
        except Exception:
            print("  WARNING: CUDA detected but PyTorch cannot execute on this GPU")
    if device.type == "cpu" and torch.backends.mps.is_available():
        device = torch.device("mps")
    print(f"device: {device}", flush=True)
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"  CUDA: {torch.version.cuda}", flush=True)
    elif device.type == "mps":
        print(f"  Accelerator: Apple MPS (Metal)", flush=True)

    # Seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # ── Predict / Interactive mode: load checkpoint with vocab ──────────────
    if args.predict or args.interactive:
        if not args.checkpoint:
            print("ERROR: --predict and --interactive require --checkpoint <path>",
                  flush=True)
            sys.exit(1)
        model, schedule, ckpt = _load_checkpoint_and_rebuild(
            args.checkpoint, device,
        )
        # Override a_len / q_len from checkpoint args so tokenization matches
        ckpt_args = ckpt.get("args", {})
        if isinstance(ckpt_args, argparse.Namespace):
            ckpt_args = vars(ckpt_args)
        args.a_len = ckpt_args.get("a_len", args.a_len)
        args.q_len = ckpt_args.get("q_len", args.q_len)

        if args.predict:
            predict_and_print(model, schedule, args.predict, args, device)
        else:
            interactive_repl(model, schedule, args, device)
        return

    # ── Training / eval-only / diagnostic: rebuild from dataset ─────────────
    train_data, heldout_data, vocab, inv_vocab, stats = build_data(
        dataset=args.dataset, a_len=args.a_len, q_len=args.q_len,
        seed=args.seed,
    )
    split_hash = stats.get("split_hash", "")
    print(f"vocab size: {len(vocab)}", flush=True)
    print(f"train samples: {len(train_data)}  "
          f"held-out: {len(heldout_data)}", flush=True)

    if args.dataset == "kaggle":
        print(f"Filtering stats: {json.dumps(stats, indent=2)}", flush=True)
        if output_dir:
            with open(os.path.join(output_dir, "filtering_stats.json"), "w") as f:
                json.dump(stats, f, indent=2)

    print("building dataloaders...", flush=True)
    train_ds = RiddleDataset(train_data)
    heldout_ds = RiddleDataset(heldout_data)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        collate_fn=collate_fn, drop_last=True,
    )
    heldout_loader = DataLoader(
        heldout_ds, batch_size=args.batch,
        collate_fn=collate_fn, drop_last=False,
    )

    print("building schedule...", flush=True)
    schedule = Schedule(args.T, device=device)

    print("building model...", flush=True)
    model = DiffusionModel(
        vocab_size=len(vocab),
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_q_len=args.q_len,
        max_a_len=args.a_len,
    ).to(device)
    print("model on device", flush=True)

    model.vocab = vocab
    model.inv_vocab = inv_vocab

    total_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {total_params:,}", flush=True)

    if args.eval_only:
        phase_name = f"eval_retro"
        output_dir = os.path.join("output", phase_name)
        os.makedirs(output_dir, exist_ok=True)
        if not args.checkpoint:
            print("ERROR: --eval-only requires --checkpoint <path>", flush=True)
            sys.exit(1)
        ckpt_dir = os.path.basename(os.path.dirname(args.checkpoint))
        ckpt_file = os.path.splitext(os.path.basename(args.checkpoint))[0]
        ckpt_label = f"{ckpt_dir}_{ckpt_file}"
        print(f"loading checkpoint: {args.checkpoint}", flush=True)
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print("checkpoint loaded", flush=True)

        for split_name, loader in [("train", train_loader),
                                    ("heldout", heldout_loader)]:
            if split_name == "train":
                print(f"\n--- Evaluating {split_name} (generating K=10, will report K=1 only)...", flush=True)
            else:
                print(f"\n--- Evaluating {split_name} (generating K=10, reporting K=1 and K=10)...", flush=True)
            (k1_em, k10_em, k1_correct, k10_correct, n_total,
             k1_f1, k10_f1, diversity, details) = (
                evaluate_both_k(model, schedule, loader, args, device)
            )
            if split_name == "train":
                print(f"  {split_name} K=1: {k1_em:.1f}% ({k1_correct}/{n_total})  "
                      f"F1: {k1_f1:.4f}", flush=True)
            else:
                print(f"  {split_name} K=1:  {k1_em:.1f}% ({k1_correct}/{n_total})  "
                      f"F1: {k1_f1:.4f}", flush=True)
                print(f"  {split_name} K=10: {k10_em:.1f}% ({k10_correct}/{n_total})  "
                      f"F1: {k10_f1:.4f}", flush=True)

            print(f"  Diversity: avg unique={diversity['mean_unique_candidates']} "
                  f"avg pairwise Jaccard={diversity['mean_pairwise_jaccard']} "
                  f"r_pb(correct, unique)={diversity['point_biserial_r']}", flush=True)

            out = {
                "checkpoint": args.checkpoint,
                "split": split_name,
                "k1_em": k1_em, "k1_correct": k1_correct, "k1_total": n_total,
                "k1_f1": k1_f1,
                "k10_em": k10_em, "k10_correct": k10_correct, "k10_total": n_total,
                "k10_f1": k10_f1,
                "diversity": diversity,
                "details": details,
            }
            fname = f"eval_{ckpt_label}_{split_name}.json"
            with open(os.path.join(output_dir, fname), "w") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
            print(f"  saved {fname}", flush=True)

    elif args.diagnostic:
        # --diagnostic mode ---------------------------------------------------
        output_dir = os.path.join("output", "diagnostics")
        os.makedirs(output_dir, exist_ok=True)

        if not args.checkpoint:
            print("ERROR: --diagnostic requires --checkpoint <path>", flush=True)
            sys.exit(1)

        # Load checkpoint metadata first (on CPU to avoid device mismatch)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        ckpt_args = ckpt.get("args", {})
        if isinstance(ckpt_args, argparse.Namespace):
            ckpt_args = vars(ckpt_args)

        print("=== Checkpoint metadata ===", flush=True)
        print(f"  step: {ckpt.get('step', 'N/A')}", flush=True)
        for key in ["T", "d_model", "layers", "n_heads", "dataset", "seed", "a_len", "q_len"]:
            ckpt_val = ckpt_args.get(key, "N/A")
            print(f"  {key}: {ckpt_val}", flush=True)

        # Validate required params vs CLI; use checkpoint as authority
        for key in ["dataset", "seed", "a_len", "q_len"]:
            ckpt_val = ckpt_args.get(key)
            if ckpt_val is not None and ckpt_val != getattr(args, key, None):
                print(f"ERROR: checkpoint {key}={ckpt_val} but CLI has "
                      f"{getattr(args, key, None)}. Rerun with --{key.replace('_', '-')} {ckpt_val}",
                      flush=True)
                sys.exit(1)

        # Rebuild schedule with checkpoint T (may differ from CLI --T default)
        ckpt_T = ckpt_args.get("T", args.T)
        if ckpt_T != args.T:
            print(f"Rebuilding schedule: T={ckpt_T} (was {args.T})", flush=True)
            schedule = Schedule(ckpt_T, device=device)
        args.T = ckpt_T
        print(f"Schedule: T={schedule.T}, "
              f"alpha_bar[T]={schedule.alpha_bar[schedule.T].item():.6f}", flush=True)

        # Validate model architecture
        for key in ["d_model", "layers", "n_heads"]:
            ckpt_val = ckpt_args.get(key)
            cli_val = getattr(args, key, None)
            if ckpt_val is not None and ckpt_val != cli_val:
                ckpt_d_ff = ckpt_args.get("d_ff", ckpt_val * 4)
                print(f"ERROR: checkpoint {key}={ckpt_val} but CLI has {cli_val}. "
                      f"Rerun with --{key.replace('_', '-')} {ckpt_val} "
                      f"[and --d-ff {ckpt_d_ff}]", flush=True)
                sys.exit(1)

        # Load state dict
        model.load_state_dict(ckpt["model"])
        print("Checkpoint state dict loaded", flush=True)

        # Select diagnostic timesteps -------------------------------------------------
        ts_info = select_diagnostic_timesteps(schedule)
        args.diag_timesteps = [t["t"] for t in ts_info]

        # Add high-noise extension for T >= 500 (Phase 4 only)
        if ckpt_T >= 500:
            extra_targets = [0.05, 0.01, 0.005]
            extra_ts = select_diagnostic_timesteps(schedule, common_targets=extra_targets)
            for et in extra_ts:
                if et["t"] not in args.diag_timesteps:
                    ts_info.append(et)
                    args.diag_timesteps.append(et["t"])
            args.diag_timesteps.sort()
            ts_info.sort(key=lambda x: x["t"])

        print(f"\nDiagnostic timesteps ({len(ts_info)}):", flush=True)
        for t in ts_info:
            print(f"  t={t['t']:3d}  t/T={t['t_over_T']:.3f}  "
                  f"alpha_bar={t['alpha_bar']:.6f}  log_snr={t['log_snr']:.2f}", flush=True)

        # Prepare training subset (66 examples for cleaner held-out comparison)
        train_subset = torch.utils.data.Subset(
            train_ds, range(min(66, len(train_ds)))
        )
        train_loader_66 = DataLoader(
            train_subset, batch_size=args.batch,
            collate_fn=collate_fn, drop_last=False,
        )
        print(f"Train subset: {len(train_subset)} examples", flush=True)
        print(f"Held-out: {len(heldout_ds)} examples", flush=True)

        # Compute checkpoint label for output directory
        ckpt_dir = os.path.basename(os.path.dirname(args.checkpoint))
        ckpt_file = os.path.splitext(os.path.basename(args.checkpoint))[0]
        ckpt_label = f"{ckpt_dir}_{ckpt_file}"

        # Run diagnostics
        results = run_diagnostics(
            model, schedule, train_loader_66, heldout_loader,
            args, device, ckpt_label,
        )

        # Optional: run on training subset
        print("\n--- Diagnostic 1: Oracle timestep grid (train subset) ---", flush=True)
        train_grid = diagnostic_timestep_grid(
            model, schedule, train_loader_66, args, device, n_draws=5,
        )
        save_timestep_table(train_grid, os.path.join(
            output_dir, ckpt_label, "timestep_grid_train.csv"
        ))
        with open(os.path.join(output_dir, ckpt_label, "timestep_grid_train.json"), "w") as f:
            json.dump(train_grid, f, indent=2, ensure_ascii=False)

        print("\nDiagnostics complete.", flush=True)

    else:
        print("starting training...", flush=True)
        # Train
        metrics = train_model(
            model, train_loader, heldout_loader, schedule, args, device,
            output_dir, split_hash=split_hash,
        )

        print(f"\nDone -- {phase_name}", flush=True)
        if args.smoke:
            print(f"  Final loss: {metrics['final_loss']:.4f}", flush=True)
            print(f"  CUDA OK: {torch.cuda.is_available()}", flush=True)

        # Smoke validation
        if args.smoke:
            if device.type == "cuda":
                print("  CUDA OK: True", flush=True)
            else:
                print("  CUDA OK: False (GPU incompatible with PyTorch build)", flush=True)
            nan_inf = any(math.isnan(l) or math.isinf(l) for l in metrics["losses"])
            assert not nan_inf, "NaN/Inf in losses"


if __name__ == "__main__":
    main()
