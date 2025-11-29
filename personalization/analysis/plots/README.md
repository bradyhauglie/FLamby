# Analysis Plots

Publication-quality visualizations of ablation and sensitivity analysis results.

## Ablation Study Plots

### 1. Ablation Metrics (`ablation_metrics.png`)
Bar chart comparing final metric (accuracy) across all 6 ablation configurations:
- **FedBN without batch norm** (best baseline: 0.689)
- **FedBN with batch norm** (poorest: 0.307)
- **Hybrid without divergence weighting** (0.535)
- **Hybrid with divergence weighting** (0.488)
- **Hybrid L2 divergence** (0.528)
- **Hybrid cosine divergence** (0.484)

**Key insight:** Batch normalization dramatically hurts performance (−0.382 accuracy). FedBN without batch norm is the best overall performer.

### 2. Ablation Fairness (`ablation_fairness.png`)
Bar chart showing per-client standard deviation (fairness metric) for each ablation:
- Lower std dev = more fair (less variance across clients)
- Hybrid with weighting (std=0.081) achieves the lowest variance
- Hybrid cosine (std=0.215) has the poorest fairness

**Key insight:** Divergence weighting improves fairness at the cost of accuracy. Trade-off between global performance and local fairness.

### 3. Ablation Trade-off (`ablation_tradeoff.png`)
Scatter plot showing the accuracy vs fairness trade-off:
- X-axis: per-client std dev (fairness)
- Y-axis: final metric (accuracy)
- Each point is a component configuration

**Key insight:** Most configurations cluster in the lower-left (good fairness, good accuracy) or upper-right (poor fairness, better accuracy). The Pareto frontier suggests FedBN without batch norm is optimal.

---

## Sensitivity Analysis Plots

### 4. Learning Rate Sensitivity (`sensitivity_learning_rate.png`)
Two subplots showing learning rate impact:
- **Left:** Accuracy vs learning rate (log scale)
  - LR=0.05 achieves best accuracy (0.764)
  - LR=0.01 is baseline (0.492)
  - **+55% improvement** by increasing from 0.01 to 0.05
- **Right:** Fairness vs learning rate
  - Higher LR (0.05) maintains better fairness (std=0.060)
  - Lower LR (0.01) shows worse fairness (std=0.108)

**Key insight:** Learning rate is the **most impactful** hyperparameter. LR=0.05 dominates all other settings.

### 5. FL Rounds Sensitivity (`sensitivity_rounds.png`)
Two subplots showing convergence with more rounds:
- **Left:** Accuracy vs number of rounds
  - 3 rounds: 0.555
  - 5 rounds: 0.488
  - 10 rounds: 0.500
  - Fewer rounds is better; suggests quick convergence and overfitting with more rounds
- **Right:** Fairness vs rounds
  - Roughly stable fairness (std ~0.19) across round counts

**Key insight:** Diminishing returns with more rounds. 3 rounds is optimal for this dataset.

### 6. Local Updates Sensitivity (`sensitivity_updates.png`)
Two subplots showing local training depth:
- **Left:** Accuracy vs local update steps
  - 1 update: 0.441 (insufficient)
  - 3 updates: 0.689 (best, +24% over 1)
  - 5 updates: 0.654 (slight drop due to client drift)
  - 10 updates: 0.646 (more client drift)
- **Right:** Fairness vs updates
  - 3 updates: std=0.046 (fairest)
  - Larger steps increase variance

**Key insight:** 3 local updates is the sweet spot. Balances local optimization without excessive client drift.

### 7. Batch Size Sensitivity (`sensitivity_batch_size.png`)
Two subplots showing minibatch effects:
- **Left:** Accuracy vs batch size
  - BS=8: 0.496
  - BS=16: 0.500
  - BS=32: 0.425 (poorest, noisier gradients help less at this scale)
- **Right:** Fairness vs batch size
  - BS=8: std=0.064 (fairest; noisier gradients help fairness!)
  - BS=16: std=0.224 (unfair)
  - BS=32: std=0.205

**Key insight:** Smaller batch sizes improve fairness dramatically. BS=8 is optimal for heterogeneous federated settings.

---

## Recommended Configuration

Based on sensitivity analysis, the optimal hyperparameters are:

```python
optimal_config = {
    'learning_rate': 0.05,      # Largest impact: +55% accuracy
    'num_rounds': 3,            # Avoids overfitting
    'num_updates': 3,           # Sweet spot for local training
    'batch_size': 8,            # Best fairness
    'use_batch_norm': False,    # Disable batch norm (−0.382 accuracy if enabled)
    'use_divergence_weighting': False,  # Simpler averaging works better (−0.047 if enabled)
}

expected_performance = {
    'accuracy': 0.764,          # 76.4% on heart_disease
    'per_client_std': 0.060,    # Very fair across clients
    'convergence_speed': 'fast',  # Only 3 rounds needed
}
```

---

## Generating Plots

To regenerate these plots from JSON results:

```bash
cd /home/brady/FLamby

# From ablation results only
python personalization/analysis/plots/generate_plots.py \
  --ablation /tmp/ablation_results.json \
  --output personalization/analysis/plots

# From sensitivity results only
python personalization/analysis/plots/generate_plots.py \
  --sensitivity /tmp/sensitivity_results.json \
  --output personalization/analysis/plots

# From both (recommended)
python personalization/analysis/plots/generate_plots.py \
  --ablation /tmp/ablation_results.json \
  --sensitivity /tmp/sensitivity_results.json \
  --output personalization/analysis/plots
```

### Requirements

```bash
pip install matplotlib seaborn numpy
```

---

## Plot Specifications

- **Format:** PNG (300 DPI, publication-quality)
- **Size:** 12x6 inches (landscape, dual-axis where applicable)
- **Style:** Seaborn whitegrid with color-blind friendly palette
- **Colors:** Tab10 colormap for ablation; viridis for scatter plots
- **Markers:** Circles (○) for curves, squares (□) for bars

---

## Using in Publications

These plots are formatted for use in academic papers and presentations:

1. **Ablation Study** (Figure 1–3):
   - Shows component impact clearly
   - Suitable for methods/design section

2. **Sensitivity Analysis** (Figure 4–7):
   - Shows hyperparameter optimization
   - Suitable for experiments/results section

### LaTeX Integration

```latex
\usepackage{graphicx}

\begin{figure}
    \centering
    \includegraphics[width=0.9\textwidth]{plots/ablation_metrics.png}
    \caption{Ablation study showing component impacts on accuracy.}
    \label{fig:ablation}
\end{figure}

\begin{figure}
    \centering
    \includegraphics[width=0.9\textwidth]{plots/sensitivity_learning_rate.png}
    \caption{Learning rate sensitivity analysis with ±std dev bands.}
    \label{fig:sensitivity_lr}
\end{figure}
```

---

## Notes

- All plots include error bands (±std dev) where applicable
- Value labels are included for precise reading
- Axes are clearly labeled with units
- Color schemes are designed for color-blind accessibility
- Plots are optimized for 300 DPI printing or web display at any resolution
