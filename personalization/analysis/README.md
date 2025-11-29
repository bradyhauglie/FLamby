# Personalization Analysis

This directory contains comprehensive analysis tools and results for evaluating personalization methods in federated learning.

## Directory Structure

```
analysis/
├── ablation/           # Component ablation studies
│   ├── ablation_study.py       # Script to run ablation tests
│   └── ablation_report.md      # Results and interpretation
├── sensitivity/        # Hyperparameter sensitivity analysis
│   ├── sensitivity_analysis.py # Script to run sensitivity tests
│   └── sensitivity_report.md   # Results and interpretation
├── analyze_results.py          # Utility to parse and analyze JSON results
├── analysis_report.md          # Comparative analysis across strategies
├── COMPREHENSIVE_ANALYSIS.md   # Master synthesis document
└── TOOLKIT_SUMMARY.md          # Quick reference guide
```

## Getting Started

### Quick Reference
See `TOOLKIT_SUMMARY.md` for quick start commands and parameter options.

### Full Analysis Workflow

1. **Run benchmarks** (in `personalization/benchmarks/`)
   ```bash
   cd /home/brady/FLamby
   PYTHONPATH=$(pwd) python personalization/benchmarks/benchmark_all_datasets.py \
     --datasets heart_disease tcga_brca --num_rounds 5 --output /tmp/results.json
   ```

2. **Analyze results** (in `analysis/`)
   ```bash
   python personalization/analysis/analyze_results.py
   ```

3. **Run ablation study** (in `analysis/ablation/`)
   ```bash
   PYTHONPATH=$(pwd) python personalization/analysis/ablation/ablation_study.py \
     --datasets heart_disease --num_rounds 5 --output /tmp/ablation_results.json
   ```

4. **Run sensitivity analysis** (in `analysis/sensitivity/`)
   ```bash
   PYTHONPATH=$(pwd) python personalization/analysis/sensitivity/sensitivity_analysis.py \
     --dataset heart_disease --output /tmp/sensitivity_results.json
   ```

5. **Review comprehensive synthesis**
   ```bash
   cat personalization/analysis/COMPREHENSIVE_ANALYSIS.md
   ```

## Key Files

### Ablation Study (`ablation/`)
Tests the impact of individual design components:
- Batch normalization effect (FedAvg vs FedBN)
- Divergence weighting effect
- Divergence metric choice (L2 vs Cosine)

See `ablation/ablation_report.md` for results.

### Sensitivity Analysis (`sensitivity/`)
Tests the impact of hyperparameters:
- Learning rate: [0.001, 0.005, 0.01, 0.05]
- FL rounds: [3, 5, 10]
- Local updates: [1, 3, 5, 10]
- Batch size: [8, 16, 32]

See `sensitivity/sensitivity_report.md` for results.

### Main Reports

- **`analysis_report.md`** - Comparative performance across strategies
- **`COMPREHENSIVE_ANALYSIS.md`** - Master synthesis with recommendations
- **`TOOLKIT_SUMMARY.md`** - Quick reference and command guide

## Results Summary

### Best Strategy
**FedBN (Local Batch Normalization)**
- Higher accuracy on both datasets
- Better fairness (lower per-client variance)
- Stable convergence

### Optimal Configuration (Heart Disease)
- Learning rate: 0.05 (+55% over 0.01)
- FL rounds: 3
- Local updates: 3
- Batch size: 8
- Batch norm: Disabled (-0.38 if enabled)

**Expected Performance:** 76% accuracy (vs 67% baseline)

## Data Flow

```
benchmark_all_datasets.py (in benchmarks/)
         ↓
   /tmp/full_benchmark_results.json
         ↓
   analyze_results.py → analysis_report.md
         ↓
   COMPREHENSIVE_ANALYSIS.md

ablation_study.py (in ablation/)
         ↓
   /tmp/ablation_results.json
         ↓
   ablation_report.md

sensitivity_analysis.py (in sensitivity/)
         ↓
   /tmp/sensitivity_results.json
         ↓
   sensitivity_report.md
```

## Output Files

Analysis scripts generate JSON results:
- `/tmp/full_benchmark_results.json` - Full benchmark results
- `/tmp/ablation_results.json` - Ablation study results
- `/tmp/sensitivity_results.json` - Sensitivity analysis results
- `/tmp/personalization_analysis.json` - Aggregated analysis

And markdown reports:
- `analysis_report.md` - Strategy comparison
- `ablation_report.md` - Component impact analysis
- `sensitivity_report.md` - Hyperparameter impact analysis
- `COMPREHENSIVE_ANALYSIS.md` - Master synthesis

## Tips

- Use `--debug` flag for fast iteration on full scripts
- Use `--device cuda` for GPU acceleration
- Set `PYTHONPATH=$(pwd)` before running from workspace root
- Check `TOOLKIT_SUMMARY.md` for estimated running times
