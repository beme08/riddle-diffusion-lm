# Diffusion-LM Riddle Solver

A Diffusion-LM-style text generation model (Li et al., 2022) trained to answer short riddles. **Scaling from 8M to 46.5M parameters** ***reduces*** **held-out exact match from 47% to 15% — even with 40× more training. A controlled diagnostic proves the bottleneck is denoiser behavior, not diffusion corruption.**

## Quick start

```bash
# Install
pip install torch numpy
git clone https://github.com/beme08/riddle-diffusion-lm.git
cd riddle-diffusion-lm
pip install -e .

# Solve a riddle (weights auto-download from Hugging Face)
riddle-solve "what gets wetter as it dries"
# → a towel
```

**Show candidate distribution:**
```bash
riddle-solve --show-candidates "what can you catch but not throw"
# Riddle: what can you catch but not throw
# Answer: a cold
# Candidates (10 samples):
#   a cold               (10) ##########
```

**Interactive REPL:**
```bash
riddle-solve
```

## Why diffusion text generation?

Diffusion models generate text by iteratively denoising Gaussian noise into word embeddings — the same paradigm as DALL-E and Stable Diffusion, but applied to language. This work is a small-scale reproducibility study with an emphasis on controlled diagnostics.

## Architecture

| Component | Detail |
|-----------|--------|
| Encoder | TransformerEncoder, norm_first, 4 heads |
| Decoder | TransformerDecoder (bidirectional — no causal mask) |
| Rounding | Weight-tied CE logits + Euclidean nearest-neighbor clamping |
| Loss | MSE (embedding) + CE (token) |
| Noise schedule | sqrt power-law β |
| Timesteps | T=200 (Phase 3) or T=500 (Phase 4) |

## Results

| Model | Params | Steps | Train EM | Held-out EM | Raw-xₜ t=2 | Degradation |
|-------|--------|-------|----------|-------------|-------------|-------------|
| Phase 3 Reconstructed | 8.0M | 500 | 87.5% | **47.0%** | 100% → 76.6% | −23 ppt |
| Phase 4 Original | 46.5M | 20,000 | 51.6% | **15.2%** | 100% → 68.3% | −32 ppt |
| Phase 4 Scheduled | 46.5M | 20,000 | 40.6% | **13.6%** | 100% → 76.6% | −23 ppt |

### Central diagnostic finding

At near-zero noise (t=2, ᾱ=0.999), clamping the raw noisy embedding `xₜ` to its nearest vocabulary entry via Euclidean distance achieves **100% token accuracy** for all three models. The learned denoiser **degrades** this to 68–77%. The denoiser actively overrides recoverable answer information.

This proves the failure is **denoiser-behavior-limited**, not diffusion-corruption-limited.

## Dataset

- **Name:** [Riddles — A Synthetic Riddle Dataset for NLP](https://www.kaggle.com/datasets/prajwaldongre/riddles-a-synthetic-riddle-dataset-for-nlp)
- **License:** CC0
- **Size:** 232 train + 66 held-out (298 unique after removing 702 SHA-256 duplicate riddles)
- **Preprocessing:** Lowercased, normalized whitespace, padded to `[q_len=28, a_len=4]`. Vocabulary built from training set only.
- **Split:** Deterministic SHA-256 of normalized riddle text.

## Advanced usage

```bash
# Evaluate Phase 3 against held-out set (requires enriched checkpoint)
python3 riddle_diffusion.py --eval-only \
  --checkpoint output/checkpoints/phase3_reconstructed/checkpoint_enriched.pt

# Predict a single riddle via the Python API
python3 riddle_diffusion.py --predict \
  "i have a head and a tail that will never meet having too many of me is always a treat what am i" \
  --checkpoint output/checkpoints/phase3_reconstructed/checkpoint_enriched.pt

# Run diagnostics
python3 riddle_diffusion.py --diagnostic \
  --checkpoint output/checkpoints/phase3_reconstructed/checkpoint_enriched.pt
```

### Reproducing each phase

Configuration files are in `configs/`:

```bash
python3 riddle_diffusion.py configs/phase3.json
python3 riddle_diffusion.py configs/phase4_original.json
python3 riddle_diffusion.py configs/phase4_scheduled.json
```

### Enriching a legacy checkpoint

Checkpoints saved before the vocab-serialization refactor need migration:

```bash
python3 migrate_checkpoint.py path/to/checkpoint.pt
# Produces path/to/checkpoint_enriched.pt
```

## Repository structure

```
├── riddle_diffusion.py        # Main implementation
├── riddle_solve.py            # CLI entry point (pip-installable)
├── migrate_checkpoint.py      # Legacy checkpoint enrichment
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── configs/                   # Reproduction configs
│   ├── phase3.json
│   ├── phase4_original.json
│   └── phase4_scheduled.json
├── case_study/
│   ├── generate.py            # HTML report generator
│   ├── case_study.html        # Standalone case study with SVG charts
│   └── assets/                # Static chart images
├── output/
│   ├── diagnostics/           # Diagnostic JSON results (all checkpoints)
│   └── eval_retro/            # Retroactive evaluation JSONs
├── tests/
│   ├── test_schedule.py
│   ├── test_checkpoint.py
│   └── test_prediction.py
└── hf/                        # Hugging Face assets
    ├── model_card.md
    ├── config.json
    └── inference.py
```

## Model weights

Published checkpoints are on Hugging Face:

- [Phase 3 Reconstructed (8M)](https://huggingface.co/Bimaldo/riddle-diffusion-phase3)
- Phase 4 Original (46.5M) — *not publicly published*
- Phase 4 Scheduled (46.5M) — *not publicly published*

The repository contains only source code, evaluation results, and diagnostic data. Model weights (`.pt`, `.safetensors`) are excluded from git.

## Report

See [`RIDDLE_DIFFUSION_REPORT.md`](RIDDLE_DIFFUSION_REPORT.md) for the full writeup with data tables and detailed analysis of all three checkpoints.

## Limitations

- **Small dataset:** 232 training examples from synthetic riddles. Results may not transfer to larger or more diverse datasets.
- **Single formulation:** Continuous embedding diffusion with Euclidean clamping. Discrete diffusion (e.g., LLaDA, D3PM) may behave differently.
- **Exact match metric:** Semantically equivalent answers are penalized. Token F1 gives a more nuanced picture.
- **Hardware:** All experiments ran on Apple MPS (M2 Max). Kaggle GPU incompatible with PyTorch 2.7 (requires sm_70+).
- **CLI requires internet for first run:** Model weights auto-download from Hugging Face.

## License

MIT
