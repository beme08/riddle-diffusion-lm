#!/usr/bin/env python3
"""Migrate a legacy checkpoint to enriched format with vocabulary metadata.

Usage:
    python3 migrate_checkpoint.py <path/to/checkpoint.pt> [--output enriched.pt]

The output file contains all original keys plus 'vocab', 'inv_vocab',
'tokenizer_pattern', and 'split_hash'.  The original file is not modified.

If --output is omitted, saves to <dirname>/checkpoint_enriched.pt.
"""

import argparse
import hashlib
import json
import os
import sys
import re

import torch

PAD_ID = 0
UNK_ID = 1


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def build_vocab(texts):
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for text in texts:
        for tok in tokenize(text):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def canonicalize_text(text):
    return " ".join(tokenize(text)).strip()


def _load_kaggle_riddles():
    import kagglehub
    path = kagglehub.dataset_download(
        "prajwaldongre/riddles-a-synthetic-riddle-dataset-for-nlp"
    )
    import csv
    rows = []
    for fname in os.listdir(path):
        if fname.endswith(".csv"):
            with open(os.path.join(path, fname), newline="",
                      encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    q = (row.get("riddle") or row.get("question") or
                         row.get("Riddle") or row.get("Question") or "").strip()
                    a = (row.get("answer") or row.get("Answer") or "").strip()
                    if q and a:
                        rows.append((q, a))
    return rows


def build_data(dataset, a_len, q_len, seed):
    import random
    rs = random.Random(seed)

    if dataset == "builtin":
        raw = [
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
    elif dataset == "kaggle":
        raw = _load_kaggle_riddles()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    pairs = []
    for q, a in raw:
        nq = canonicalize_text(q)
        na = canonicalize_text(a)
        if nq and na:
            pairs.append((nq, na, q, a))

    seen_q = set()
    unique_pairs = []
    for nq, na, orig_q, orig_a in pairs:
        if nq in seen_q:
            continue
        seen_q.add(nq)
        unique_pairs.append((nq, na))

    filtered = []
    for nq, na in unique_pairs:
        if len(tokenize(na)) <= a_len:
            filtered.append((nq, na))

    train_pairs, heldout_pairs = [], []
    for nq, na in filtered:
        bucket = int(hashlib.sha256(nq.encode()).hexdigest()[:8], 16) % 100
        if bucket < 80:
            train_pairs.append((nq, na))
        else:
            heldout_pairs.append((nq, na))

    train_texts = []
    for nq, na in train_pairs:
        train_texts.append(nq)
        train_texts.append(na)
    for nq, na in heldout_pairs:
        train_texts.append(nq)

    vocab = build_vocab(train_texts)
    inv_vocab = {v: k for k, v in vocab.items()}

    def encode_pair(pair):
        nq, na = pair
        riddle_tokens = tokenize(nq)[:q_len]
        rid = [vocab.get(t, UNK_ID) for t in riddle_tokens]
        rid += [PAD_ID] * (q_len - len(rid))
        ans_tokens = tokenize(na)[:a_len]
        aid = [vocab.get(t, UNK_ID) for t in ans_tokens]
        aid += [PAD_ID] * (a_len - len(aid))
        return (rid, aid)

    train_data = [encode_pair(p) for p in train_pairs]
    heldout_data = [encode_pair(p) for p in heldout_pairs]
    rs.shuffle(train_data)

    split_material = "".join(
        f"{nq}||{na}||{int(hashlib.sha256(nq.encode()).hexdigest()[:8], 16) % 100}"
        for nq, na in filtered
    )
    split_hash = hashlib.sha256(split_material.encode()).hexdigest()[:16]

    return vocab, inv_vocab, split_hash, len(train_data), len(heldout_data)


def encode(tokens, vocab, max_len):
    ids = [vocab.get(t, UNK_ID) for t in tokens[:max_len]]
    ids += [PAD_ID] * (max_len - len(ids))
    return ids


def decode(ids, inv_vocab):
    ids = [int(i) for i in ids if int(i) != PAD_ID]
    return " ".join(inv_vocab[i] for i in ids)


def normalize_answer(text):
    tokens = tokenize(text)
    if not tokens:
        return ""
    result = [tokens[0]]
    seen = {tokens[0]}
    for t in tokens[1:]:
        if t in seen:
            continue
        seen.add(t)
        result.append(t)
    return " ".join(result)


def main():
    parser = argparse.ArgumentParser(
        description="Migrate legacy checkpoint to enriched format."
    )
    parser.add_argument("checkpoint", type=str, help="Path to checkpoint.pt")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path (default: <dir>/checkpoint_enriched.pt)")
    args = parser.parse_args()

    ckpt_path = args.checkpoint
    if not os.path.exists(ckpt_path):
        print(f"ERROR: checkpoint not found: {ckpt_path}", flush=True)
        sys.exit(1)

    output_path = args.output
    if output_path is None:
        ckpt_dir = os.path.dirname(ckpt_path)
        output_path = os.path.join(ckpt_dir, "checkpoint_enriched.pt")

    print(f"Loading checkpoint: {ckpt_path}", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    if isinstance(ckpt_args, argparse.Namespace):
        ckpt_args = vars(ckpt_args)

    dataset = ckpt_args.get("dataset", "kaggle")
    a_len = ckpt_args.get("a_len", 4)
    q_len = ckpt_args.get("q_len", 28)
    seed = ckpt_args.get("seed", 42)

    if ckpt.get("vocab") is not None:
        print("Checkpoint already has vocabulary metadata.", flush=True)
        sys.exit(0)

    print(f"Rebuilding vocabulary from dataset '{dataset}' "
          f"(a_len={a_len}, q_len={q_len}, seed={seed})...", flush=True)
    vocab, inv_vocab, split_hash, n_train, n_heldout = (
        build_data(dataset, a_len, q_len, seed)
    )
    print(f"  Vocab size: {len(vocab)}", flush=True)
    print(f"  Train: {n_train}, Held-out: {n_heldout}", flush=True)
    print(f"  Split hash: {split_hash}", flush=True)

    # Validation 1: vocab length vs embedding rows
    emb_weight = ckpt["model"].get("emb.weight")
    if emb_weight is not None:
        n_emb_rows = emb_weight.shape[0]
        if len(vocab) != n_emb_rows:
            print(
                f"ERROR: vocab size ({len(vocab)}) does not match "
                f"embedding rows ({n_emb_rows}). Check dataset/args.",
                flush=True,
            )
            sys.exit(1)
        print(f"  ✓ Vocab size matches embedding rows ({n_emb_rows})", flush=True)

    # Validation 2: round-trip consistency
    errors = 0
    for token, idx in vocab.items():
        back = inv_vocab.get(idx)
        if back is None or back != token:
            print(f"  ✗ inv_vocab[{idx}] = '{back}' but vocab['{token}'] = {idx}",
                  flush=True)
            errors += 1
    if errors == 0:
        print(f"  ✓ All {len(vocab)} vocab entries round-trip correctly",
              flush=True)
    else:
        print(f"ERROR: {errors} vocabulary round-trip errors", flush=True)
        sys.exit(1)

    # Add vocabulary metadata
    ckpt["vocab"] = vocab
    ckpt["inv_vocab"] = inv_vocab
    vocab_json = json.dumps(vocab, sort_keys=True)
    ckpt["vocab_hash"] = hashlib.sha256(vocab_json.encode()).hexdigest()[:16]
    ckpt["tokenizer_pattern"] = r"[a-z0-9']+"
    ckpt["split_hash"] = split_hash

    torch.save(ckpt, output_path)
    print(f"Saved enriched checkpoint: {output_path}", flush=True)
    print(f"  vocab_hash: {ckpt['vocab_hash']}", flush=True)
    print(f"  split_hash: {ckpt['split_hash']}", flush=True)
    print(f"  tokenizer_pattern: {ckpt['tokenizer_pattern']}", flush=True)

    # Validation 3: reproduce evaluation predictions
    print("\nValidation: run `--eval-only` to verify predictions are reproduced.",
          flush=True)


if __name__ == "__main__":
    main()
