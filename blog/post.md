---
title: "I trained a Diffusion-LM to solve riddles. Scaling up made it *worse*."
date: 2026-07-12
---

# I trained a Diffusion-LM to solve riddles. Scaling up made it *worse*.

Diffusion models are famous for generating images — DALL-E, Stable Diffusion, Midjourney. But the same idea works for text. The core loop is the same: start with noise, iteratively denoise, end with a coherent output.

I built a [Diffusion-LM](https://arxiv.org/abs/2205.14217)-style model from scratch to solve short riddles. Nothing fancy — a Transformer encoder reads the riddle, a decoder denoises Gaussian noise into answer word embeddings.

What happened when I scaled the model from 8M to 46.5M parameters? **Held-out exact match dropped from 47% to 15%.** More parameters, more training, worse results.

Here's what I found and how you can try it yourself.

---

## What I built

The model works in three steps:

1. **Encode** the riddle into a latent representation (Transformer encoder, 4 layers).
2. **Iteratively denoise** Gaussian noise into answer embeddings (Transformer decoder, bidirectional — no causal mask).
3. **Round** the denoised embedding to the nearest vocabulary word via Euclidean distance.

Training on 232 synthetic riddles for 500 steps gave decent results:

| Model | Params | Steps | Train EM | Held-out EM |
|-------|--------|-------|----------|-------------|
| Phase 3 | 8M | 500 | 87.5% | **47.0%** |
| Phase 4 Original | 46.5M | 20,000 | 51.6% | **15.2%** |
| Phase 4 Scheduled | 46.5M | 20,000 | 40.6% | **13.6%** |

Scaling 6× and training 40× longer hurt both train *and* held-out performance.

## The diagnostic that explained everything

I built a controlled diagnostic: clamp the *raw noisy input* `x_t` to the nearest vocabulary word at the lowest noise level (t=2, where ᾱ=0.999 — essentially clean input).

**Raw `x_t` achieves 100% token accuracy for every single model.** All the answer information is present in the noise. The learned denoiser then actively *discards* it — dropping accuracy to 68–77%.

The bottleneck isn't the diffusion corruption. It's the denoiser overfitting on 232 examples and destroying signal that was already there.

## How to try it yourself

The model is packaged as a CLI tool. Clone the repo, install, and solve riddles:

```bash
git clone https://github.com/beme08/riddle-diffusion-lm.git
cd riddle-diffusion-lm
pip install -e .
```

That's it. The model weights auto-download from Hugging Face on first use.

**Solve a single riddle:**
```bash
riddle-solve "what has a head and a tail but no body"
# → a clock
```

**Interactive mode** (just type riddles):
```bash
riddle-solve
```

**See all candidate answers** from the diffusion sampler:
```bash
riddle-solve --show-candidates "what can you catch but not throw"
```

**Use GPU** (auto-detects MPS on Mac and CUDA on Linux):
```bash
riddle-solve --device cuda "what runs all around a backyard yet never moves"
```

**More samples** for better majority voting:
```bash
riddle-solve --k-samples 20 "what gets wetter the more it dries"
```

### What to expect

The Phase 3 model (8M params) gets about 47% of held-out riddles right. It's good at common riddles but will give wrong answers sometimes — that's the nature of a small model trained on 232 examples.

## The bigger picture

This project reproduces a finding from recent scaling literature (Buchanan 2025, Bonnaire 2025): on very small datasets, larger models memorize harder and generalize worse. The diagnostic framework — comparing raw `x_t` accuracy against denoised accuracy — provides a direct way to test *where* the bottleneck is in any diffusion text model.

If you're building a diffusion language model, don't assume the problem is the noise schedule. Check whether your denoiser is preserving or destroying information first.

---

**Links:**
- GitHub: [github.com/beme08/riddle-diffusion-lm](https://github.com/beme08/riddle-diffusion-lm)
- Model weights: [huggingface.co/Bimaldo/riddle-diffusion-phase3](https://huggingface.co/Bimaldo/riddle-diffusion-phase3)
- Full writeup: [`RIDDLE_DIFFUSION_REPORT.md`](https://github.com/beme08/riddle-diffusion-lm/blob/main/RIDDLE_DIFFUSION_REPORT.md)
