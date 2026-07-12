# Riddle Diffusion Model -- Phase 5 Report

## Environment

| Item | Value |
|------|-------|
| Hardware | Apple M4 MacBook Pro, 16 GB unified memory |
| OS | Darwin 25.4.0 (arm64) |
| Python | 3.9.6 |
| PyTorch | 2.7.1 |
| CUDA | N/A (P100 incompatibility with PyTorch 2.7 build) |
| GPU backend | Apple MPS (Metal Performance Shaders) |
| Repository | `~/riddle-diffusion/` (private git, moved from TB3 repo) |

## Dataset

**Kaggle**: `prajwaldongre/riddles-a-synthetic-riddle-dataset-for-nlp` (CC0 license).
- 1,000 raw rows, 702 duplicate after normalization, 298 unique.
- 232 train / 66 held-out (SHA-256 split).
- Vocabulary built from training set only (516 tokens).

**Builtin**: 87 synthetic riddles hard-coded in `build_data`.
- 71 train / 16 held-out.

Common: `PAD_ID=0, UNK_ID=1, a_len=4, q_len=28`.

## Model Architecture

- **Encoder**: TransformerEncoder with `norm_first=True`, 4 attention heads.
- **Decoder**: TransformerDecoder with `norm_first=True`, no causal mask (bidirectional diffusion).
- **Weight tying**: CE logits via `F.linear(pred_x0, emb.weight)`.
- **Clamping**: Euclidean nearest-neighbor: `argmax(2 logits - ||emb_i||^2)`.
- **Loss**: MSE + CE.
- **Noise schedule**: sqrt power-law: `beta_min + (beta_max - beta_min) * sqrt(t / (T-1))`.
- **Embedding init**: `nn.init.normal_(std=0.1)`.

## Phase Results

| Phase | Dataset | d_model | Layers | T | Params | Steps | Time | Final loss | Peak LR | Schedule |
|-------|:-------:|:-------:|:------:|:-:|:------:|:-----:|:----:|:----------:|:-------:|:--------:|
| 1 (smoke) | builtin | 64 | 2 | 50 | 288 K | 10 | 7 s | 6.73 | 3e-4 | constant |
| 2 | builtin | 256 | 4 | 200 | 2.9 M | 6,000 | 377 s | 0.0084 | 3e-4 | constant |
| 3 | kaggle | 256 | 4 | 200 | 8.0 M | 500 | 32 s | 0.27 | 3e-4 | constant |
| 4 (orig) | kaggle | 512 | 6 | 500 | 46.5 M | 20,000 | 4,350 s | 0.029 | 3e-4 | constant |
| 4 (scheduled) | kaggle | 512 | 6 | 500 | 46.5 M | 20,000 | 19,589 s | 0.0033 | 1e-4 | warmup+cosine |

### Metric Table
*Evaluation using the same seed, same 66-example split. K=1 derived from first candidate of K=10 generation. Token F1 is a secondary metric (exact match remains primary).*

| Checkpoint | Params | K | Train EM | Train F1 | Held-out EM | Held-out F1 |
|-----------|:------:|:-:|:--------:|:--------:|:-----------:|:-----------:|
| Phase 3 | 8.0 M | 1 | 168/192 (87.5%) | 0.9597 | **31/66 (47.0%)** | 0.7124 |
| Phase 3 | 8.0 M | 10 | — | — | **31/66 (47.0%)** | 0.7190 |
| Phase 4 (orig) | 46.5 M | 1 | 99/192 (51.6%) | 0.9034 | **10/66 (15.2%)** | 0.5692 |
| Phase 4 (orig) | 46.5 M | 10 | — | — | **10/66 (15.2%)** | 0.5692 |
| Phase 4 (scheduled) | 46.5 M | 1 | 78/192 (40.6%) | 0.8827 | **9/66 (13.6%)** | 0.6035 |
| Phase 4 (scheduled) | 46.5 M | 10 | 76/192 (39.6%) | 0.8804 | **9/66 (13.6%)** | 0.6091 |

**K=10 did not improve over K=1 for either checkpoint.** The same number of held-out examples were answered correctly (31/66 for Phase 3, 10/66 for Phase 4). Token F1 improved marginally for Phase 3 (0.7124 → 0.7190), suggesting tiebreaks resolved slightly more favorably.

### Phase Details

**Phase 1 (Smoke test):** Verified GPU pipeline on MPS. 10 steps, loss decreasing, no NaN/Inf, no shape errors. All tensor operations on MPS-allocated memory.

**Phase 2 (Built-in, full):** 6,000 steps, d_model=256, layers=4, T=200. Train EM=90.6% after `normalize_answer` fix resolved decodes without trailing duplicate stripping. Held-out EM=6.25% (1/16). Dataset too small for reliable generalization.

**Phase 3 (Kaggle, 500-step checkpoint):** 500 steps, d_model=256, layers=4, T=200. Train EM=87.5% (168/192), held-out EM=47.0% (31/66). The small 8.0M (kaggle vocab) model achieves reasonable fit and generalization on 232 training examples. K=10 provides no EM gain. Phase 3 was reconstructed after the original checkpoint was overwritten; the reconstruction matches the original held-out EM (31/66) and was verified before diagnostic use.

**Phase 4 (Original, 20,000-step checkpoint):** 46.5M parameters, d_model=512, 6 layers, T=500, 20,000 steps. LR=3e-4 constant. Train canonical EM=51.6% (99/192), held-out EM=15.2% (10/66). Loss spikes at steps 11,200 and 15,400.

**Phase 4 (Scheduled, 20,000-step checkpoint):** Same architecture and data as Phase 4 original, but LR=1e-4 with 500-step linear warmup and cosine decay to 1e-5. Loss stability improved dramatically (0.0033 final loss, no spikes), but held-out EM fell to 13.6% (9/66). Train canonical EM also dropped to 40.6% (78/192).

### Diagnostic Results (Three-Way Comparison)

Diagnostics run via `--diagnostic` mode on all three checkpoints. Each diagnostic evaluates the model on the same 66 held-out examples and 66 training examples (subset). The oracle timestep grid tests one-step denoising from `x_t ~ q(x_t | x_0)` at 8-11 timesteps spanning the full noise range (5 noise draws per timestep). The decoding modes test three conditions with 3 draws per example: A=full reverse chain, B=pure-noise one-shot at t=T, C=gold-corrupted one-shot at t=T.

**Raw-x_t nearest-neighbor baseline:** Added as Diagnostic 1 condition. Instead of running the model denoiser, clamp the noisy embedding `x_t` directly to its nearest vocab embedding via `argmax(2·x_t·emb_i - ||emb_i||^2)`. At t=2 (ᾱ=0.999), `x_t ≈ x_0` because noise variance is negligible, so this should achieve near-perfect token accuracy. If the model's accuracy is below the raw baseline, the model is actively overriding the answer signal.

| Metric | P3 Recon (8M, T=200) | P4 Orig (46.5M, T=500) | P4 Sched (46.5M, T=500) |
|--------|:--------------------:|:----------------------:|:-----------------------:|
| **Train oracle tok acc (t=2, ᾱ≈0.999)** | 96.0% | 96.2% | 98.5% |
| **Train raw-x_t baseline (t=2)** | 100.0% | 100.0% | 100.0% |
| **Train CE (t=2)** | 0.25 | 0.27 | 0.18 |
| **Train MSE (t=2)** | 0.101 | 0.002 | 0.001 |
| **Held-out oracle tok acc (t=2)** | 76.6% | 68.3% | 76.6% |
| **Held-out raw-x_t baseline (t=2)** | **100.0%** | **100.0%** | **100.0%** |
| **Signal degradation (raw − model)** | **−23.4 ppt** | **−31.7 ppt** | **−23.4 ppt** |
| **Held-out oracle tok acc (t=T)** | 73.1% | 68.3% | 76.3% |
| **Held-out CE (t=2)** | 1.57 | 2.89 | 2.19 |
| **Held-out MSE (t=2)** | 0.109 | 0.016 | 0.009 |
| **Decoding A (full chain) EM** | **50.0%** | 15.7% | 13.6% |
| **Decoding B (pure noise 1-shot) EM** | 49.5% | 11.6% | 19.7% |
| **Decoding C (gold-corrupted 1-shot) EM** | 53.0% | 13.6% | 21.7% |
| **Oracle vs free-running tok acc (low ᾱ)** | 75.9% vs 72.0% | 68.3% vs 68.3% | 75.1% vs 74.6% |
| **State drift (low ᾱ)** | **3.9 ppt** | **0.0 ppt** | **0.5 ppt** |
| **Oracle vs free-running tok acc (high ᾱ)** | 72.7% vs 69.6% | 68.3% vs 68.6% | 72.9% vs 73.1% |
| **State drift (high ᾱ)** | **3.2 ppt** | **−0.3 ppt** | **−0.2 ppt** |

### Phase 4 Training Dynamics

- Training took 72.5 min (4,350 s) at ~0.21 s/step with batch 64 on MPS.
- Loss dropped from ~57 to ~0.007 over 20,000 steps.
- Periodic loss spikes (e.g., step 11,200: 0.96; step 15,400: 0.27) — consistent with lr=3e-4 being too high for the 46.5M model.
- Despite spikes, the model always recovered to pre-spike loss levels within ~500 steps.

### Reconcile Previously Reported 15.2%

The Phase 4 held-out EM of 15.2% was originally reported from the initial training run (K=10 evaluation during `train_model`). The retroactive evaluation confirms:
- K=1: **exactly 15.2% (10/66)** — matches the original K=10 result exactly.
- K=10: **exactly 15.2% (10/66)** — same result (K=10 doesn't improve for this checkpoint).
- The 15.2% is stable across independent evaluations of the same checkpoint.

### K=10 Best-of-K Sampling (Batched Parallel)

- All K samples generated in **parallel** via `run_sample(..., batch_size=K)`.
- `run_sample` broadcasts memory and riddle mask across the batch dimension, runs one denoising trajectory with batch-size-10 tensors.
- Tiebreak: majority vote, then mean log-probability via `score_sequence` (denoiser forward pass at t=0).
- K=10 provides no EM improvement for either checkpoint on this dataset and task; token F1 improves marginally for Phase 3 (0.7124 → 0.7190).

### Diagnostic Findings

The three-way comparison reveals nuanced findings about the training-sampling gap, model scale, and signal degradation:

1. **Raw-x_t nearest-neighbor baseline shows the learned denoiser discards recoverable information.** At t=2 (ᾱ=0.999), the raw noisy embedding `x_t` is near-identical to `x_0` (noise variance ≈ 0.001). Clamping `x_t` directly gives 100.0% token accuracy for all three checkpoints. Yet all three denoisers achieve lower accuracy: reconstructed Phase 3=76.6% (−23.4 ppt), Phase 4 Original=68.3% (−31.7 ppt), Phase 4 Scheduled=76.6% (−23.4 ppt). The corruption process preserves sufficient answer information; the learned denoiser actively discards or overrides it.

2. **State drift is not uniform across scales.** Phase 4 Original has literally zero state drift (oracle = free-running = 68.3% at every timestep). Phase 4 Scheduled has 0.5-1.3 ppt drift. Phase 3 has 2.5-4.3 ppt drift — a non-trivial amount. This is counterintuitive: the smallest model (8M) accumulates more drift than the largest (46.5M). This may be because P3's lower capacity produces noisier single-step predictions, which compound through the chain. However, P3 also has the highest EM (50%), suggesting that whatever drift it accumulates does not necessarily lead to wrong answers.

3. **One-step denoising accuracy varies by model.** Phase 3 shows accuracy that varies with noise level (72-77% depending on t). Phase 4 Original shows accuracy that is **exactly flat** at 68.3% for every single t — the model ignores the timestep entirely and produces the same prediction regardless of input noise. Phase 4 Scheduled is also flat (76.2-76.6%). This flatness is a hallmark of memorization: the model maps every `(riddle, noise_level)` pair to a fixed answer, and the conditioning on `x_t` is ignored for held-out data.

4. **All models achieve high training accuracy** (96-98% tok acc at all noise levels). All three models can recover training answers from pure noise. This confirms that all models overfit the training set; the question is how much they generalize.

5. **Phase 3 has non-trivial state drift but still achieves 50% EM.** The drift (2.5-4.3 ppt) shows that accumulated prediction errors do not necessarily cascade. Some noise in the chain may even help by preventing overconfident wrong predictions.

6. **Decoding mode comparison:** Phase 3 shows nearly equal EM across all three conditions (≈50%). Phase 4 Original slightly favors the full chain (15.7% > 11.6-13.6%). Phase 4 Scheduled shows chain degradation (A=13.6% < B=19.7%, C=21.7%). The LR schedule reversed the chain behavior but did not change the absolute accuracy ceiling.

### Updated Hypotheses

The three-way comparison with Phase 3 reconstructed confirms and refines the earlier hypotheses:

1. **Model scale vs dataset size (primary):** 46.5M parameters on 232 training examples is severely overparameterized. Both Phase 4 models memorize the training set (96-98% token accuracy) but achieve only 68-77% on held-out — with the characteristic flat accuracy across noise levels that indicates timestep-agnostic predictions. Phase 3 (8.0M parameters) also memorizes training (96%) but achieves 77% held-out token accuracy and ~50% EM. The Phase 4 models are 5.8× larger but produce 3.1× worse held-out EM (47% → 15%). This strongly supports the overparameterization hypothesis: the larger models have enough capacity to memorize every training example completely, which degrades their ability to use the riddle conditioning signal for held-out cases.

2. **State drift is model-dependent and not uniformly fatal.** Phase 3 has 2.5-4.3 ppt drift, while Phase 4 Original has 0.0 ppt (literally zero) and Phase 4 Scheduled has ≤1.3 ppt. Phase 3's drift coexists with 3× higher held-out EM. This suggests that some state drift is acceptable and may not be the bottleneck.

3. **Raw-x_t baseline proves the learned denoiser discards or overrides recoverable information.** At t=2, raw clamping gives 100% token accuracy for every model. The denoiser degrades this to 68-77%. For Phase 4 Original (68.3% model vs 100% raw), this is a 32 percentage point degradation. The failure is denoiser/model-behavior-limited, not diffusion-corruption-limited. The corruption process preserves sufficient answer information; the learned denoiser actively discards or overrides it. This degradation could result from conditioning dominance, objective weighting, or the model learning a question-to-answer lookup instead of preserving input evidence — the raw-x_t experiment alone does not isolate the mechanism.

4. **LR schedule changes chain dynamics but not the accuracy ceiling.** Phase 4 Scheduled has higher one-shot EM than chain EM, while Phase 4 Original has the opposite pattern. The schedule swapped which decoding mode works better, but both are capped at 15-22% EM.

5. **T=200 vs T=500 may matter, but architecture is the dominant factor.** Reconstructed Phase 3 (T=200), Phase 4 (T=500). The shorter chain introduces less opportunity for drift, but the raw-x_t baseline shows the failure is denoiser-behavior-limited, not chain-length-limited. The architecture difference (8M with 4 layers, d_model=256 vs 46.5M with 6 layers, d_model=512) is the more likely explanation.

## Deviations from Plan

| Planned | Actual | Notes |
|---------|--------|-------|
| CUDA GPU (Kaggle P100) | Apple MPS (local) | P100 requires sm_70+; installed PyTorch built for sm_70+. |
| Phase 3 steps=6000 | 500 steps preserved | 6000-step result overwritten during benchmark. |
| Phase 4 train eval | collected retroactively | Retroactive eval saved predictions with votes, scores, F1. |
| K=10 vs K=1 comparison | K=1 derived from first of K=10 | Removes seed confound; same batch for both metrics. |
| K=10 evaluation progress | batched parallel (B=K) | Single forward pass per diffusion step for all K samples. |
| Phase 3 checkpoint | Overwritten by Phase 4, **later reconstructed** | Reconstructed with matching held-out EM (31/66). Diagnostics confirm 50% EM with 4% state drift. |
| Diagnostics mode | Added, includes raw-x_t baseline | `--diagnostic` flag with oracle grid, decoding modes, state accuracy, raw nearest-neighbor baseline. |

## Code Structure

| Component | Lines | Description |
|-----------|-------|-------------|
| `Schedule` | ~50 | Noise schedule, q_sample, q_posterior |
| `DiffusionModel` | ~320 | Transformer encoder+decoder, weight-tied CE, clamping |
| `train_model` | ~130 | AdamW, gradient clipping, checkpointing |
| `evaluate` | ~95 | Single-K evaluation, majority-vote best-of-K |
| `evaluate_both_k` | ~110 | Generates K=10, derives K=1 from first candidate, token F1 |
| `run_sample` | ~30 | DDPM denoising loop, batched multi-sample |
| `build_data` | ~220 | Dataset loading, normalization, SHA-256 split |
| `main` | ~150 | Argument parsing, device detection, train or eval-only |

## Files

```
~/riddle-diffusion/
  riddle_diffusion.py              -- Main implementation
  RIDDLE_DIFFUSION_REPORT.md       -- This report
  phase4_output.log                -- Phase 4 (original) training output
  phase4_eval_output.log           -- Phase 4 retroactive evaluation output
  phase3_eval_output.log           -- Phase 3 retroactive evaluation output
  phase4_scheduled_output.log      -- Phase 4 (scheduled) training output
  phase4_scheduled_eval_output.log -- Phase 4 (scheduled) evaluation output
    output/
      smoke/                         -- Phase 1 artifacts
      phase_builtin_k1/              -- Phase 2 artifacts
      phase_kaggle_k1/               -- Phase 4 (46.5M, 6k steps) — original Phase 3 overwritten
      phase_kaggle_k10/              -- Phase 4 original artifacts (3e-4 constant, 20k steps)
      phase_kaggle_scheduled/        -- Phase 4 scheduled artifacts (1e-4, warmup+cosine)
      checkpoints/
        phase3_reconstructed/        -- Phase 3 reconstructed (8M, T=200, 500 steps)
      eval_retro/                    -- Retroactive evaluations (all checkpoints)
      diagnostics/
        phase3_reconstructed_checkpoint/     -- Phase 3 diagnostics (incl. raw-x_t baseline)
        phase_kaggle_scheduled_checkpoint/   -- Phase 4 diagnostics
        phase_kaggle_k10_checkpoint/         -- Phase 4 diagnostics
```

## Limitations

1. **No causal mask** (diffusion is inherently bidirectional).
2. **Fixed answer length** (a_len=4); PAD-termination for shorter answers.
3. **Untrained held-out vocabulary** → UNK_ID=1 for any unseen token.
4. **Exact-match metric** is strict; semantically equivalent answers penalized.
5. **`normalize_answer`** deduplicates repeated tokens; may distort certain ground-truth answers.
6. **Train EM computed on 192 of 232 training examples** (last batch dropped due to `drop_last=True`).
7. **K=10 produces near-identical samples** (only 1.1-1.3 unique candidates out of 10). This is likely due to the deterministic denoising process with Euclidean clamping. Results may differ with stochastic sampling or alternative rounding.
8. **Diversity analysis is exploratory** — 66 held-out examples with limited diversity range make point-biserial estimates unreliable.
9. **Phase 3 checkpoint reconstructed** — The original was overwritten but has been re-trained with matching held-out EM (31/66). Diagnostics confirm 50% EM decoding, 4% state drift, and the same raw-x_t baseline degradation pattern.

## Candidate Diversity

The K=10 best-of-K evaluation included diversity metrics for the Phase 4 scheduled checkpoint:

| Metric | Train (192 examples) | Held-out (66 examples) |
|--------|:-------------------:|:----------------------:|
| Mean unique candidates (out of 10) | 1.078 | 1.258 |
| Mean pairwise token Jaccard | 0.9911 | 0.9686 |
| Point-biserial r (diversity vs correctness) | -0.0827 | -0.1676 |

The 10 generated samples are nearly identical — only 1.08 unique canonical answers out of 10 on the training set, and 1.26 on held-out. Pairwise Jaccard > 0.97 confirms near-zero diversity. This directly explains why K=10 never improves EM: there is essentially one unique candidate to vote on.

The point-biserial correlation is weakly negative, meaning more diversity weakly associates with incorrect predictions (the opposite of what best-of-K hopes for). However, with only 66 held-out examples and a very narrow diversity range, this should be treated as exploratory only.

## Conclusions

1. **Diffusion corruption is not the primary bottleneck near clean inputs.** At t=2 (ᾱ=0.999), nearest-neighbor decoding of `x_t` recovers 100% of gold content tokens. Passing the same signal through the learned denoiser reduces token accuracy to 76.6% for reconstructed Phase 3 and 68.3% for Phase 4 Original. The corruption process preserves sufficient answer information; the learned denoiser actively discards or overrides it.

2. **The larger model damages recoverable information more severely.** Phase 4 Original (46.5M parameters) degrades the raw-x_t signal by 31.7 ppt versus 23.4 ppt for both reconstructed Phase 3 (8.0M) and Phase 4 Scheduled (46.5M). This is not a simple capacity effect — Phase 4 Scheduled has the same architecture as Phase 4 Original but produces less degradation under LR scheduling.

3. **Phase 4 appears insensitive to noise level.** Both Phase 4 checkpoints show identical held-out token accuracy at every ᾱ value from 0.999 to 0.001 (68.3% flat for Original, 76.2-76.6% for Scheduled). The model produces the same prediction regardless of how corrupted `x_t` is, suggesting it relies heavily on the conditioning (riddle encoding) path and weakly on `x_t`.

4. **LR scheduling stabilizes the objective but does not repair decoding behavior.** Phase 4 Scheduled has more stable training (no loss spikes, final loss 0.003 vs 0.029) but similar or worse held-out EM (13.6% vs 15.2%). The scheduled model shows an interesting reversal where one-shot decoding outperforms the full chain (B=19.7% > A=13.6%), suggesting the chain may be destructive, but both modes are well below reconstructed Phase 3's 50% EM.

5. **K=10 fails because samples have almost no diversity.** Mean unique candidates = 1.08-1.26 out of 10, pairwise token Jaccard > 0.97. Without diversity, best-of-K voting degrades to single-sample decoding.

6. **Reconstructed Phase 3 remains substantially stronger at 50% EM versus 15.7%.** This is the best supported result: an 8.0M model with T=200, 500 training steps outperforms a 46.5M model with T=500, 20,000 steps by 3.2×. The raw-x_t baseline rules out diffusion corruption as the primary explanation. The mechanism behind Phase 3's advantage remains an open question — lower capacity may limit memorization, shorter chains may reduce signal degradation, or the training dynamics at 500 steps may produce a qualitatively different solution.

   If pursued further, promising directions (in order of expected impact):
   - **Increase dataset size** (the dominant constraint); data augmentation from the 1,000 raw rows or a larger riddle dataset
   - **Reduce model scale** to 4-8M parameters (matching reconstructed Phase 3's architecture)
   - **Add noise or dropout during training** to condition the denoiser on preserving input evidence
   - **Use stochastic sampling or temperature** in the denoising chain to increase candidate diversity for best-of-K
