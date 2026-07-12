#!/usr/bin/env python3
"""Build a standalone case-study HTML page from diagnostic artifacts."""

import json
import io
import os
import base64

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = "case_study.html"

# ── Load diagnostic data ──────────────────────────────────────────────────

BASE = "output/diagnostics"
CHECKPOINTS = {
    "Phase 3 Recon (8M, T=200)": "phase3",
    "Phase 4 Orig (46.5M, T=500)": "phase4_original",
    "Phase 4 Sched (46.5M, T=500)": "phase4_scheduled",
}

def load_grid(label, subdir):
    path = os.path.join(BASE, subdir, "timestep_grid.json")
    if not os.path.exists(path):
        print(f"  skipping {label}: {path} not found")
        return None
    with open(path) as f:
        return json.load(f)

def load_results(subdir):
    path = os.path.join(BASE, subdir, "diagnostic_results.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

grids = {}
results = {}
for label, subdir in CHECKPOINTS.items():
    g = load_grid(label, subdir)
    if g:
        grids[label] = g
    r = load_results(subdir)
    if r:
        results[label] = r
    print(f"  loaded {subdir}")

# ── Training loss curves ──────────────────────────────────────────────────

def load_training_metrics(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None

train_metrics = {
    "Phase 4 Original": load_training_metrics(
        "output/phase_kaggle_k10/metrics.json"
    ),
    "Phase 4 Scheduled": load_training_metrics(
        "output/phase_kaggle_scheduled/metrics.json"
    ),
}

# ── Curated examples ─────────────────────────────────────────────────────

correct_examples = [
    {"riddle": "i speak without a mouth and hear without ears i have no body but i come alive with the wind what am i", "gold": "an echo", "pred": "an echo", "note": ""},
    {"riddle": "what has a head and a tail that are only made of gold", "gold": "a coin", "pred": "a coin", "note": ""},
    {"riddle": "i have keys but no locks i have space but no room you can enter but can't go inside what am i", "gold": "a keyboard", "pred": "a keyboard", "note": ""},
    {"riddle": "what comes once in a minute twice in a moment but never in a thousand years", "gold": "the letter m", "pred": "the letter m", "note": ""},
    {"riddle": "what has legs but doesn't walk", "gold": "a table", "pred": "a table", "note": ""},
]

failure_examples = [
    {"riddle": "i have a head and a tail that will never meet having too many of me is always a treat what am i", "gold": "a coin", "pred": "a coin tree", "note": "extra-token error: model appends 'tree'"},
    {"riddle": "what goes up but never comes down", "gold": "age", "pred": "an rain", "note": "semantically unrelated prediction"},
    {"riddle": "what goes up and down but never moves", "gold": "stairs", "pred": "a staircase of", "note": "extra-token error: model appends 'of'"},
    {"riddle": "what starts with 'e' ends with 'e' and contains one letter", "gold": "an envelope", "pred": "a envelope an", "note": "multiple extra tokens + unusual structure"},
    {"riddle": "what tastes better than it smells", "gold": "a tongue", "pred": "a clock", "note": "high-confidence wrong answer (lp=−0.17)"},
]


# ── Helper: figure to base64 SVG ─────────────────────────────────────────

def fig_to_svg(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", dpi=150)
    buf.seek(0)
    svg = buf.getvalue().decode("utf-8")
    plt.close(fig)
    return svg


# ═══════════════════════════════════════════════════════════════════════════
#  Chart 1: Raw-x_t vs Denoiser Token Accuracy
# ═══════════════════════════════════════════════════════════════════════════

colors = {
    "Phase 3 Recon (8M, T=200)": ("#4C72B0", "#A0C3E8"),
    "Phase 4 Orig (46.5M, T=500)": ("#DD8452", "#F4CFA0"),
    "Phase 4 Sched (46.5M, T=500)": ("#55A868", "#A9DFBF"),
}

fig1, ax1 = plt.subplots(figsize=(8, 5))
for label, g in grids.items():
    alpha_bars = [r["alpha_bar"] for r in g]
    model_acc = [r["tok_acc_mean"] * 100 for r in g]
    raw_acc = [r["raw_tok_acc_mean"] * 100 for r in g]
    c, c_raw = colors.get(label, ("#888", "#bbb"))
    ax1.plot(alpha_bars, model_acc, "-o", color=c, label=f"{label} (model)", markersize=4)
    ax1.plot(alpha_bars, raw_acc, "--s", color=c_raw, label=f"{label} (raw x\u209c)", markersize=3, alpha=0.7)

ax1.set_xlabel("Noise level \u03b1\u0304  (1 = clean, 0 = pure noise)")
ax1.set_ylabel("Token accuracy (%)")
ax1.set_title("Raw-x\u209c Nearest-Neighbor vs Denoiser Accuracy Across Noise Levels")
ax1.set_xlim(0, 1.02)
ax1.set_ylim(0, 105)
ax1.legend(fontsize=8, loc="lower left")
ax1.grid(True, alpha=0.3)
ax1.axvline(x=0.999, color="gray", linestyle=":", alpha=0.5, label="near-clean (t=2)")

chart1_svg = fig_to_svg(fig1)

# Mark the key annotation separately
chart1_note = (
    "At near-zero noise (right edge, \u03b1\u0304=0.999), raw-x\u209c nearest-neighbor "
    "achieves 100% token accuracy for all three models. "
    "The denoiser degrades this to 68\u201377%, confirming that the learned model "
    "actively discards or overrides recoverable answer information."
)

# ═══════════════════════════════════════════════════════════════════════════
#  Chart 2: Training Loss Curves
# ═══════════════════════════════════════════════════════════════════════════

fig2, ax2 = plt.subplots(figsize=(8, 4))
for label, m in train_metrics.items():
    if m is None or "losses" not in m:
        continue
    losses = m["losses"]
    steps = list(range(1, len(losses) + 1))
    c = "#DD8452" if "Original" in label else "#55A868"
    ax2.plot(steps, losses, color=c, label=label, linewidth=0.5, alpha=0.8)
    # Smooth with rolling window
    if len(losses) > 100:
        window = 50
        smooth = np.convolve(losses, np.ones(window)/window, mode="valid")
        ax2.plot(range(window, len(losses) + 1), smooth, color=c, linewidth=2,
                 label=f"{label} (smoothed)")

ax2.set_xlabel("Training step")
ax2.set_ylabel("Loss (MSE + CE)")
ax2.set_title("Training Loss")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
chart2_svg = fig_to_svg(fig2)

# ═══════════════════════════════════════════════════════════════════════════
#  Chart 3: Decoding EM Bar Chart
# ═══════════════════════════════════════════════════════════════════════════

fig3, ax3 = plt.subplots(figsize=(7, 4))
labels_decoding = list(results.keys())
conds = ["A", "B", "C"]
cond_labels = ["Full chain", "Pure noise\n1-shot", "Gold-corrupted\n1-shot"]
x = np.arange(len(conds))
width = 0.25

for i, label in enumerate(labels_decoding):
    r = results[label]
    if r is None or "decoding_modes" not in r:
        continue
    dms = r["decoding_modes"]
    vals = [dms[c]["em_mean"] * 100 for c in conds]
    offset = (i - (len(labels_decoding) - 1) / 2) * width
    c = list(colors.values())[i][0]
    ax3.bar(x + offset, vals, width, label=label, color=c, alpha=0.85)

ax3.set_xticks(x)
ax3.set_xticklabels(cond_labels)
ax3.set_ylabel("Exact match (%)")
ax3.set_title("Decoding Mode Comparison")
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3, axis="y")
chart3_svg = fig_to_svg(fig3)

# ═══════════════════════════════════════════════════════════════════════════
#  Chart 4: K=10 Diversity (Phase 4 Scheduled)
# ═══════════════════════════════════════════════════════════════════════════

fig4, ax4 = plt.subplots(figsize=(6, 3.5))

# Load eval data for Phase 4 scheduled
try:
    with open("output/eval_retro/eval_phase4_scheduled_checkpoint_heldout.json") as f:
        eval_data = json.load(f)
    details = eval_data.get("details", [])
    unique_counts = [d.get("unique_candidates", 1) for d in details]
    if not unique_counts:
        # compute from samples if not stored
        unique_counts = []
        for d in details:
            samples = d.get("samples", [])
            canons = set(s.get("canon", "") for s in samples)
            unique_counts.append(len(canons))
    ax4.hist(unique_counts, bins=range(1, 12), align="left", rwidth=0.7,
             color="#55A868", edgecolor="white")
    ax4.set_xlabel("Unique candidates (out of 10)")
    ax4.set_ylabel("Number of examples")
    ax4.set_title("K=10 Candidate Diversity (Phase 4 Scheduled, Held-out)")
    ax4.set_xticks(range(1, 11))
    mean_u = np.mean(unique_counts)
    ax4.axvline(x=mean_u, color="red", linestyle="--", alpha=0.7,
                label=f"Mean = {mean_u:.2f}")
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3, axis="y")
except Exception as e:
    ax4.text(0.5, 0.5, f"Diversity data unavailable:\n{e}",
             transform=ax4.transAxes, ha="center", va="center")
chart4_svg = fig_to_svg(fig4)

# ═══════════════════════════════════════════════════════════════════════════
#  Build HTML
# ═══════════════════════════════════════════════════════════════════════════

# Metric table HTML
def build_metric_table():
    rows_data = [
        ("Model", "Params", "Steps", "Train EM", "Held-out EM", "Decoding A EM", "Raw-x\u209c t=2", "Drift"),
        ("Phase 3 Recon", "8.0M", "500", "87.5%", "47.0%", "50.0%", "100% \u2192 76.6%", "3.9 ppt"),
        ("Phase 4 Orig", "46.5M", "20,000", "51.6%", "15.2%", "15.7%", "100% \u2192 68.3%", "0.0 ppt"),
        ("Phase 4 Sched", "46.5M", "20,000", "40.6%", "13.6%", "13.6%", "100% \u2192 76.6%", "0.5 ppt"),
    ]
    html = '<table class="metric-table">\n'
    for i, row in enumerate(rows_data):
        tag = "th" if i == 0 else "td"
        html += "  <tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in row) + "</tr>\n"
    html += "</table>\n"
    return html

# Examples HTML
def build_examples(examples, label):
    html = f"<h3>{label}</h3>\n"
    for ex in examples:
        note_html = f' <span class="note">({ex["note"]})</span>' if ex["note"] else ""
        html += f"""<div class="example {'correct' if 'correct' in label.lower() else 'failure'}">
  <div class="riddle">{ex["riddle"]}</div>
  <div class="answers">
    <span class="gold">Gold: {ex["gold"]}</span>
    <span class="pred">Pred: {ex["pred"]}</span>{note_html}
  </div>
</div>
"""
    return html

page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Diffusion-LM Riddle Solver — Case Study</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.6;
    max-width: 960px;
    margin: 0 auto;
    padding: 20px;
    color: #333;
    background: #fff;
  }}
  h1 {{ font-size: 1.8em; border-bottom: 2px solid #4C72B0; padding-bottom: 8px; }}
  h2 {{ font-size: 1.3em; margin-top: 2em; color: #2c3e50; }}
  h3 {{ font-size: 1.1em; }}
  .chart {{ margin: 20px 0; text-align: center; }}
  .chart svg {{ max-width: 100%; height: auto; }}
  .chart-note {{ font-size: 0.9em; color: #666; font-style: italic; margin-top: -10px; margin-bottom: 20px; }}
  table.metric-table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
  table.metric-table th {{ background: #4C72B0; color: white; padding: 8px 10px; text-align: center; font-size: 0.85em; }}
  table.metric-table td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: center; font-size: 0.9em; }}
  table.metric-table tr:nth-child(even) td {{ background: #f5f8ff; }}
  .example {{
    background: #f8f9fa; border-left: 4px solid #4C72B0;
    padding: 10px 14px; margin: 10px 0; border-radius: 0 6px 6px 0;
  }}
  .example.correct {{ border-left-color: #55A868; }}
  .example.failure {{ border-left-color: #DD8452; }}
  .riddle {{ font-size: 0.9em; color: #555; }}
  .answers {{ margin-top: 4px; }}
  .gold {{ font-weight: 600; color: #2c3e50; margin-right: 16px; }}
  .pred {{ font-weight: 600; color: #4C72B0; margin-right: 8px; }}
  .note {{ font-size: 0.85em; color: #999; }}
  .conclusion {{ background: #f0f4f8; padding: 16px; border-radius: 8px; margin: 20px 0; }}
  .limitation {{ font-size: 0.9em; color: #666; }}
  @media (max-width: 600px) {{
    table.metric-table {{ font-size: 0.75em; }}
    table.metric-table th, table.metric-table td {{ padding: 4px 6px; }}
  }}
</style>
</head>
<body>

<h1>Diffusion-LM Riddle Solver: A Controlled Scaling Experiment</h1>

<p class="limitation">
This is a research case study, not a production system. The model was trained
on 232 synthetic riddles and evaluated on 66 held-out examples. Results should
be interpreted as a controlled learning experiment, not a general-purpose
riddle-solving system.
</p>

<!-- ── 1. Research Question ──────────────────────────────────────────── -->
<h2>1. Research Question</h2>
<p>
Can a Diffusion-LM-style text generation model (Li et al., 2022) learn to
answer short riddles from limited training data, and how does its behavior
change when scaled from 8M to 46.5M parameters?
</p>

<!-- ── 2. Architecture ───────────────────────────────────────────────── -->
<h2>2. Architecture</h2>
<p>
The model uses continuous embedding diffusion: a Transformer encoder reads
the riddle text, then a Transformer decoder iteratively denoises Gaussian
noise into word embeddings. A weight-tied projection and Euclidean
nearest-neighbor clamping convert embeddings to discrete tokens. The model
is trained with MSE + cross-entropy loss on the denoising objective.
</p>
<ul>
  <li><strong>Encoder:</strong> TransformerEncoder (norm_first, 4 heads)</li>
  <li><strong>Decoder:</strong> TransformerDecoder (norm_first, no causal mask — bidirectional)</li>
  <li><strong>Rounding:</strong> Weight-tied CE logits + Euclidean clamping</li>
  <li><strong>Loss:</strong> MSE (embedding) + CE (token)</li>
  <li><strong>Schedule:</strong> sqrt power-law noise schedule</li>
</ul>

<!-- ── 3. Metric Table ───────────────────────────────────────────────── -->
<h2>3. Three-Checkpoint Comparison</h2>
{build_metric_table()}

<!-- ── 4. Scaling Failure ────────────────────────────────────────────── -->
<h2>4. The Scaling Failure</h2>
<p>
The 8M parameter model (500 training steps) achieves 47% held-out exact
match and 50% decoding EM. Scaling to 46.5M parameters (40× more) and
training for 20,000 steps (40× longer) <em>reduces</em> held-out EM to
15%. The larger model does not underfit — it achieves 96–98% token accuracy
on training data — but it generalizes substantially worse.
</p>

<div class="chart">
  {chart2_svg}
</div>
<p class="chart-note">
Training loss curves for the two Phase 4 checkpoints. The scheduled run
(orange) shows stable convergence without loss spikes.
</p>

<!-- ── 5. Raw-x_t vs Denoiser Diagnostic ─────────────────────────────── -->
<h2>5. Raw-x\u209c vs Denoiser: The Signal Degradation Finding</h2>
<p>
A nearest-neighbor baseline was added to the diagnostic suite: instead of
passing the noisy embedding x<sub>t</sub> through the learned denoiser,
clamp it directly to its nearest vocabulary embedding. At t=2 (\u03b1\u0304=0.999,
near-zero noise), the raw signal is 100% accurate for all three models.
</p>

<div class="chart">
  {chart1_svg}
</div>
<p class="chart-note">
{chart1_note}
</p>

<p>
<strong>Key insight:</strong> The corruption process preserves sufficient answer
information. The learned denoiser actively discards or overrides it.
Phase 4 Original degrades the signal by 32 percentage points (the largest
degradation). The failure is therefore denoiser-behavior-limited, not
diffusion-corruption-limited.
</p>

<div class="chart">
  {chart3_svg}
</div>
<p class="chart-note">
Decoding mode comparison. Phase 3 Recon achieves ~50% EM across all three
conditions. Phase 4 models plateau at 12\u201322%.
</p>

<!-- ── 6. K=10 Diversity ─────────────────────────────────────────────── -->
<h2>6. Why K=10 Best-of-K Doesn\u2019t Help</h2>

<div class="chart">
  {chart4_svg}
</div>
<p class="chart-note">
Candidate diversity for Phase 4 Scheduled, held-out set. Mean unique
candidates = 1.26 out of 10.
</p>

<p>
Best-of-K sampling produces almost no diversity: 1.08\u20131.26 unique canonical
answers out of 10 draws. Pairwise token Jaccard similarity exceeds 0.97.
Without diversity, majority voting cannot improve over single-sample decoding.
The deterministic denoising process with Euclidean clamping is the likely cause.
</p>

<!-- ── 7. Example Predictions ────────────────────────────────────────── -->
<h2>7. Example Predictions (Selected Held-Out Examples)</h2>
<p class="limitation">
These examples were curated to show representative successes and failures.
They are not randomly sampled.
</p>

{build_examples(correct_examples, "✅ Correct Predictions")}
{build_examples(failure_examples, "❌ Representative Failures")}

<!-- ── 8. Conclusions ────────────────────────────────────────────────── -->
<h2>8. Conclusions and Limitations</h2>

<div class="conclusion">
<h3>Supported Findings</h3>
<ol>
  <li><strong>Diffusion corruption is not the primary bottleneck</strong> near
  clean inputs. Raw-x<sub>t</sub> achieves 100% accuracy; the denoiser
  degrades it.</li>
  <li><strong>The larger model damages recoverable information more
  severely.</strong> Phase 4 Original degrades the signal by 32 ppt vs 23 ppt
  for Phase 3.</li>
  <li><strong>Phase 4 is insensitive to noise level.</strong> Token accuracy
  is flat (68.3%) at every \u03b1\u0304 from 0.999 to 0.001, suggesting
  conditioning-path dominance.</li>
  <li><strong>LR scheduling stabilizes training but does not fix decoding.</strong>
  The scheduled model has lower loss but similar EM to the original.</li>
  <li><strong>K=10 fails due to lack of candidate diversity.</strong> 1.08\u20131.26
  unique answers out of 10.</li>
  <li><strong>Phase 3 reconstructed remains the best checkpoint</strong> at
  50% decoding EM vs 15.7% for Phase 4.</li>
</ol>
</div>

<div class="conclusion" style="background: #fef9ef;">
<h3>Limitations</h3>
<ul>
  <li>Dataset of 232 synthetic riddles is small. Results may not transfer to
  larger or more diverse datasets.</li>
  <li>Continuous embedding diffusion with Euclidean clamping is one specific
  formulation; discrete diffusion (e.g., LLaDA) may behave differently.</li>
  <li>Phase 3 was reconstructed after the original checkpoint was overwritten.
  Its performance matches the original (47% EM) but was verified independently.</li>
  <li>Exact match is a strict metric. Semantically equivalent answers are
  penalized.</li>
</ul>
</div>

<p class="limitation" style="text-align:center; margin-top:3em;">
Generated from diagnostic artifacts. See
<a href="https://github.com/anomalyco/Composite-Wall-Conduction-TB3">repository</a>
for full report and code.
</p>

</body>
</html>
"""

with open(OUTPUT, "w") as f:
    f.write(page_html)

print(f"Case study page written to {OUTPUT}")
print(f"  Size: {os.path.getsize(OUTPUT) / 1024:.1f} KB")
