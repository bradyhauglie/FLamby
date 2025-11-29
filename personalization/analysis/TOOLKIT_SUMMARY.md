# Personalization Analysis Toolkit Summary

## Available Scripts and Outputs

### 1. Benchmark Runner
**File:** `personalization/benchmarks/benchmark_all_datasets.py`

**Purpose:** Run full benchmarks comparing FedBN and Hybrid Personalization across datasets

**Usage:**
```bash
PYTHONPATH=$(pwd) python personalization/benchmarks/benchmark_all_datasets.py \
  --datasets heart_disease tcga_brca \
  --num_rounds 5 \
  --output /tmp/full_benchmark_results.json
```

**Output:** `/tmp/full_benchmark_results.json`
- Loss histories per round
- Final metrics (accuracy, AUC, Dice)
- Per-client metrics and divergences

**Key Metrics:**
- Accuracy (global and per-client)
- Loss convergence
- AUC and Dice coefficient
- Per-client fairness (variance, std)

---

### 2. Analysis Script
**File:** `personalization/analysis/analyze_results.py`

**Purpose:** Parse benchmark JSON and compute summary statistics

**Usage:**
```bash
python personalization/analysis/analyze_results.py
```

**Output:**
- `/tmp/personalization_analysis.json` - Machine-readable summary
- `personalization/analysis/analysis_report.md` - Human-readable report

**Metrics Extracted:**
- AUC, Dice, Accuracy per strategy
- Per-client mean/std/variance
- Comparative rankings

---

### 3. Ablation Study
**File:** `personalization/analysis/ablation/ablation_study.py`

**Purpose:** Test impact of individual components on performance

**Usage:**
```bash
PYTHONPATH=$(pwd) python personalization/analysis/ablation/ablation_study.py \
  --datasets heart_disease \
  --num_rounds 5 \
  --output /tmp/ablation_results.json
```

**Tested Components:**
1. **Batch Normalization Effect**
   - FedAvg without batch norm
   - FedBN with batch norm

2. **Divergence Weighting Effect**
   - Hybrid without divergence weighting
   - Hybrid with divergence weighting

3. **Divergence Metric Comparison**
   - L2 divergence
   - Cosine divergence

**Output:**
- `/tmp/ablation_results.json` - Raw results
- `personalization/analysis/ablation/ablation_report.md` - Analysis

---

### 4. Sensitivity Analysis
**File:** `personalization/analysis/sensitivity/sensitivity_analysis.py`

**Purpose:** Test impact of hyperparameters on performance

**Usage:**
```bash
PYTHONPATH=$(pwd) python personalization/analysis/sensitivity/sensitivity_analysis.py \
  --dataset heart_disease \
  --output /tmp/sensitivity_results.json
```

**Tested Hyperparameters:**
1. **Learning Rate:** [0.001, 0.005, 0.01, 0.05]
2. **FL Rounds:** [3, 5, 10]
3. **Local Updates:** [1, 3, 5, 10]
4. **Batch Size:** [8, 16, 32]

**Output:**
- `/tmp/sensitivity_results.json` - Raw results
- `personalization/analysis/sensitivity/sensitivity_report.md` - Analysis

---

## Analysis Outputs

### Comparative Analysis Report
**File:** `personalization/analysis/analysis_report.md`

Contains comparison tables for each dataset showing:
- AUC, Dice, Accuracy metrics
- Per-client mean accuracy
- Per-client standard deviation (fairness)
- Strategy rankings

### Ablation Report
**File:** `personalization/analysis/ablation/ablation_report.md`

Contains:
- Component comparison table
- Impact of batch normalization
- Impact of divergence weighting
- Metric comparison results

### Sensitivity Report
**File:** `personalization/analysis/sensitivity/sensitivity_report.md`

Contains:
- Learning rate sensitivity table and interpretation
- FL rounds sensitivity table
- Local updates sensitivity table
- Batch size sensitivity table

### Comprehensive Analysis
**File:** `personalization/analysis/COMPREHENSIVE_ANALYSIS.md`

Master synthesis document containing:
1. Executive summary of key findings
2. Comparative performance analysis (Part 1)
3. Ablation study results and interpretation (Part 2)
4. Sensitivity analysis results (Part 3)
5. Actionable recommendations (Part 4)
6. Future work suggestions (Part 5)

---

## Quick Start Workflow

### 1. Run Full Benchmarks
```bash
cd /home/brady/FLamby
PYTHONPATH=$(pwd) python personalization/benchmarks/benchmark_all_datasets.py \
  --datasets heart_disease tcga_brca \
  --num_rounds 5 \
  --output /tmp/full_benchmark_results.json
```

### 2. Analyze Results
```bash
python personalization/analysis/analyze_results.py
# Outputs: /tmp/personalization_analysis.json
#          personalization/analysis/analysis_report.md
```

### 3. Run Ablation Study
```bash
PYTHONPATH=$(pwd) python personalization/analysis/ablation/ablation_study.py \
  --datasets heart_disease \
  --num_rounds 5 \
  --output /tmp/ablation_results.json
# Outputs: /tmp/ablation_results.json
#          personalization/analysis/ablation/ablation_report.md
```

### 4. Run Sensitivity Analysis
```bash
PYTHONPATH=$(pwd) python personalization/analysis/sensitivity/sensitivity_analysis.py \
  --dataset heart_disease \
  --output /tmp/sensitivity_results.json
# Outputs: /tmp/sensitivity_results.json
#          personalization/analysis/sensitivity/sensitivity_report.md
```

### 5. Read Comprehensive Analysis
```bash
cat personalization/analysis/COMPREHENSIVE_ANALYSIS.md
```

---

## Key Findings Summary

### Best Strategy: FedBN (Local Batch Normalization)

**Why:**
- Higher accuracy on both datasets
- Better fairness (lower per-client variance)
- More stable convergence
- No catastrophic failure on complex datasets

### Optimal Hyperparameters (Heart Disease)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Learning Rate | 0.05 | +55% accuracy over 0.01 |
| FL Rounds | 3 | Avoids overfitting; faster convergence |
| Local Updates | 3 | Sweet spot for balance |
| Batch Size | 8 | Maintains fairness (std=0.064) |
| Batch Norm | Disabled | -0.38 accuracy if enabled |
| Divergence Weighting | Disabled | Hurts accuracy (-0.047) |

### Performance Targets

**Heart Disease (after optimization):**
- Accuracy: ~76% (vs 67% baseline)
- AUC: ~0.82
- Per-client std: 0.06 (fair)

**TCGA-BRCA (FedBN only):**
- Accuracy: 72% (vs 38% with Hybrid)
- Per-client std: 0.21 (limited by dataset)

---

## Data Files Location

### Input Data (Generated)
- `/tmp/full_benchmark_results.json` - Full benchmark results
- `/tmp/ablation_results.json` - Ablation study results
- `/tmp/sensitivity_results.json` - Sensitivity analysis results

### Reports (Generated)
- `personalization/analysis/analysis_report.md` - Comparative analysis
- `personalization/analysis/ablation/ablation_report.md` - Ablation findings
- `personalization/analysis/sensitivity/sensitivity_report.md` - Sensitivity findings
- `personalization/analysis/COMPREHENSIVE_ANALYSIS.md` - Master synthesis

---

## Running Time Estimates

| Test | Datasets | Time | Notes |
|------|----------|------|-------|
| Benchmark (debug) | 1 | 10 min | 3 rounds, small dataset |
| Benchmark (full) | 2 | 40 min | 5 rounds, full dataset |
| Ablation | 1 | 60 min | 6 component tests |
| Sensitivity | 1 | 120 min | 13 configurations |

---

## Tips for Custom Analysis

### Running on Specific Datasets
```bash
# Heart disease only
--datasets heart_disease

# TCGA-BRCA only
--datasets tcga_brca

# IXI (note: requires numpy < 2.0 or fix)
--datasets ixi
```

### Debug Mode (Fast)
```bash
# Reduces dataset to debug subset
--debug
```

### Custom Output Paths
```bash
--output /custom/path/results.json
```

### GPU Acceleration
```bash
--device cuda  # If GPU available
```

---

## Troubleshooting

### Issue: "No module named 'personalization'"
**Solution:** Set PYTHONPATH before running
```bash
PYTHONPATH=$(pwd) python ...
```

### Issue: "FedTcgaBrca.__init__() got an unexpected keyword argument 'debug'"
**Solution:** Already fixed in dataset wrappers; ensure you're using latest code

### Issue: Long execution time
**Solution:** Use `--debug` flag to run on smaller dataset first

### Issue: Out of memory
**Solution:** Reduce batch size or use `--debug` mode

---

## Citation

If you use these analysis tools, please cite:
```bibtex
@misc{flamby_personalization_analysis,
  title={Personalization Methods for Federated Learning: Ablation and Sensitivity Analysis},
  author={Brady Hauglie and Team},
  year={2025},
  organization={FLamby Project}
}
```
