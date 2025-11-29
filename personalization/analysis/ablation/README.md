# Ablation Study

This directory contains tools and results for ablation studies that test the impact of individual design components on personalization performance.

## What is Ablation?

Ablation removes or modifies individual components to understand their contribution to overall performance. This helps identify which design choices actually matter.

## Components Tested

### 1. Batch Normalization Effect
- **FedAvg (no batch norm)** - Baseline averaging
- **FedBN (with batch norm)** - Local batch norm parameters

**Question:** Does batch norm help or hurt?

### 2. Divergence Weighting Effect
- **Hybrid (no weighting)** - Simple divergence metric
- **Hybrid (with weighting)** - Weighted aggregation based on divergence

**Question:** Does weighting by divergence improve fairness or accuracy?

### 3. Divergence Metric Comparison
- **L2 divergence** - Euclidean distance
- **Cosine divergence** - Angular distance

**Question:** Which divergence metric works better?

## Running Ablation Studies

### Basic Usage
```bash
cd /home/brady/FLamby
PYTHONPATH=$(pwd) python personalization/analysis/ablation/ablation_study.py \
  --datasets heart_disease \
  --num_rounds 5 \
  --output /tmp/ablation_results.json
```

### On Multiple Datasets
```bash
PYTHONPATH=$(pwd) python personalization/analysis/ablation/ablation_study.py \
  --datasets heart_disease tcga_brca \
  --num_rounds 5 \
  --output /tmp/ablation_results.json
```

### Debug Mode (Fast)
```bash
PYTHONPATH=$(pwd) python personalization/analysis/ablation/ablation_study.py \
  --datasets heart_disease \
  --num_rounds 3 \
  --debug \
  --output /tmp/ablation_results.json
```

## Output Files

- **`/tmp/ablation_results.json`** - Raw results (6 ablation variants)
  - Fields: final_loss, final_metric, per_client_std, per_client_variance, status
  - Variants: fedbn_no_bn, fedbn_with_bn, hybrid_no_weighting, hybrid_with_weighting, hybrid_divergence_l2, hybrid_divergence_cosine

- **`ablation_report.md`** - Human-readable analysis
  - Comparison table
  - Key findings for each ablation
  - Impact magnitude calculations

## Key Findings (Heart Disease Dataset)

### Batch Normalization Impact
- **FedBN with BN:** Accuracy 0.307 (metric), std 0.077
- **FedBN no BN:** Accuracy 0.689 (metric), std 0.118
- **Impact:** -0.38 accuracy drop when batch norm enabled ❌

**Interpretation:** Local batch norm synchronization actually hurts heterogeneous data. This makes sense because each client has different batch statistics, and forcing normalization to local statistics can hurt global model quality.

### Divergence Weighting Impact
- **Hybrid without weighting:** Accuracy 0.535 (metric), std 0.186
- **Hybrid with weighting:** Accuracy 0.488 (metric), std 0.081
- **Impact:** -0.047 accuracy drop when weighting enabled ❌

**Interpretation:** Divergence-weighted aggregation reduces variance but at the cost of accuracy. Simple averaging may be better for this dataset.

### Divergence Metric Comparison
- **L2 divergence:** Accuracy 0.528 (metric), std 0.057 ✅
- **Cosine divergence:** Accuracy 0.484 (metric), std 0.215 ❌

**Interpretation:** L2 divergence outperforms cosine on this dataset, and provides better fairness (lower std).

## Interpretation Guide

### What Numbers Mean

**Metric (Accuracy)**
- Range: 0.0 to 1.0
- Higher is better
- Compare within same dataset only

**Per-client std**
- Measures fairness across clients
- Range: 0.0 to 1.0
- Lower is more fair (less variance between clients)

**Per-client variance**
- Similar to std, but squared
- Used for statistical analysis

## Script Structure

```python
# Main function
run_ablation_benchmark(
    datasets=['heart_disease'],
    num_rounds=5,
    debug=False,
    output_path='/tmp/ablation_results.json'
)

# Tests all 6 ablation variants:
# 1. fedbn_no_bn (baseline)
# 2. fedbn_with_bn (batch norm enabled)
# 3. hybrid_no_weighting (divergence metric only)
# 4. hybrid_with_weighting (divergence-weighted averaging)
# 5. hybrid_divergence_l2 (L2 divergence)
# 6. hybrid_divergence_cosine (Cosine divergence)
```

## Extending Ablation

To test new components:

1. Add new variant function in `ablation_study.py`
2. Add to `run_ablation_benchmark()` results dictionary
3. Re-run script
4. Results automatically included in JSON and report

Example new variant:
```python
def evaluate_ablation_variant(strategy_name, strategy_config):
    # Create strategy with custom config
    # Run FL training
    # Evaluate on test set
    # Return metrics
```

## Tips

- Start with `--debug` flag for fast iteration
- Use `--num_rounds 3` for testing, `--num_rounds 10` for publication
- Results saved to JSON even if script interrupted (partial results)
- Review `ablation_report.md` for human-readable summary
- Use `PYTHONPATH=$(pwd)` to ensure correct imports
