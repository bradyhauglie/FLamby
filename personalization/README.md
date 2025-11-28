# Personalization in Federated Learning

This folder contains implementations of personalization methods for federated learning in medical applications, extending the FLamby benchmark framework.

## Overview

Personalization in federated learning addresses the challenge of non-IID (non-independent and identically distributed) data across multiple medical centers. This folder implements:

1. **FedBN (Federal Batch Normalization)**: Maintains local batch normalization statistics per client while aggregating other model parameters
2. **Hybrid Personalization**: Combines FedBN with divergence-weighted aggregation for improved fairness and performance

## Structure

```
personalization/
├── models/                      # Neural network model implementations
│   ├── fedbn_models.py         # FedBN models for different datasets
│   ├── hybrid_personalization.py # Hybrid model wrapper and mixin
│   └── __init__.py
├── strategies/                  # Federated learning training strategies
│   ├── hybrid_fed_avg.py        # HybridFedAvg strategy implementation
│   └── __init__.py
├── utils/                       # Utility functions
│   ├── divergence.py            # Divergence metrics (L2, cosine, MMD, etc.)
│   ├── metrics.py               # Fairness and convergence evaluation
│   └── __init__.py
├── benchmark_example.py         # Example benchmark comparing methods
└── README.md                    # This file
```

## Installation

This folder extends the existing FLamby installation. Ensure you have:

1. FLamby installed (from parent directory)
2. PyTorch installed
3. Standard ML libraries (numpy, pandas, scikit-learn)

```bash
cd /path/to/FLamby
pip install -e .  # Install parent FLamby package
```

## Models

### FedBN Models

FedBN models maintain local batch normalization statistics per client:

```python
from personalization.models import FedBNHeartDiseaseBaseline
import torch

# Create a FedBN model for Heart Disease dataset
model = FedBNHeartDiseaseBaseline(
    input_dim=13,
    output_dim=1,
    hidden_dim=64,
    use_batch_norm=True
)

# Get shared parameters (aggregatable)
shared_params = model.get_shared_parameters()

# Get local parameters (non-aggregatable, like BN stats)
local_params = model.get_local_parameters()
```

**Available FedBN Models:**

1. **FedBNHeartDiseaseBaseline**: Binary classification for heart disease prediction
   - Input: 13 features (tabular data)
   - Architecture: 13 → 64 → 1
   - Local BN layers: BatchNorm1d(64)

2. **FedBNTCGABaseline**: Cancer genomics binary classification
   - Input: 39 gene expression features
   - Architecture: 39 → 128 → 64 → 1
   - Local BN layers: BatchNorm1d(128), BatchNorm1d(64)

3. **FedBNIXISegmentation**: Medical image segmentation (convolutional)
   - Input: Single-channel 64×64 images
   - Architecture: Conv2D encoder-decoder
   - Local BN layers: Multiple BatchNorm2d in encoder

### Hybrid Personalization Model

Wraps a base model with divergence-based aggregation:

```python
from personalization.models import HybridPersonalizationModel, FedBNHeartDiseaseBaseline

# Create base FedBN model
base_model = FedBNHeartDiseaseBaseline(input_dim=13, output_dim=1)

# Wrap with hybrid personalization
model = HybridPersonalizationModel(
    base_model=base_model,
    divergence_metric="l2"  # Options: "l2", "cosine", "wasserstein"
)

# Get aggregation weight based on divergence
weight = model.get_aggregation_weight(
    divergence=0.5,
    inverse_divergence=True
)  # Returns 1.0 / (0.5 + eps) normalized across clients
```

## Strategies

### HybridFedAvg

Complete federated learning training strategy with FedBN and divergence weighting:

```python
from personalization.strategies import HybridFedAvg
from flamby.datasets.fed_heart_disease import FedHeartDisease, BaselineLoss
import torch

# Create dataset
dataset = FedHeartDisease(center=0, train=True)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

# Create model and strategy
model = FedBNHeartDiseaseBaseline(input_dim=13, output_dim=1)

strategy = HybridFedAvg(
    training_dataloaders=[dataloader],  # One per client
    model=model,
    loss=BaselineLoss(),
    optimizer_class=torch.optim.SGD,
    learning_rate=0.01,
    num_updates=50,
    nrounds=10,
    use_divergence_weighting=True,
    divergence_metric="l2",  # Options: "l2", "cosine", "wasserstein"
    device="cpu"
)

# Run federated learning
final_model, metrics = strategy.run()

# Access metrics
print(f"Loss history: {metrics['round_losses']}")
print(f"Client weights: {metrics['client_weights_per_round']}")
print(f"Divergences: {metrics['divergences_per_round']}")
```

**HybridFedAvg Parameters:**

- `training_dataloaders`: List of DataLoaders, one per client
- `model`: The neural network model to train
- `loss`: Loss function compatible with FLamby
- `optimizer_class`: torch.optim optimizer class
- `learning_rate`: Learning rate for local training
- `num_updates`: Number of local SGD steps per round
- `nrounds`: Number of federated learning rounds
- `use_divergence_weighting`: Enable divergence-based aggregation
- `divergence_metric`: Type of divergence ("l2", "cosine", "wasserstein")
- `device`: "cpu" or "cuda"

**Output:**

Returns `(final_model, metrics_dict)` where metrics_dict contains:
- `round_losses`: Loss per round
- `client_weights_per_round`: Aggregation weights per round
- `divergences_per_round`: Client divergences per round

## Utilities

### Divergence Metrics

Compute various divergence metrics between client parameters and data distributions:

```python
from personalization.utils.divergence import (
    compute_gradient_divergence,
    compute_data_divergence,
    compute_mmd,
    compute_kl_divergence,
    compute_ks_distance
)

# Gradient divergence (between model parameters)
params1 = [p.detach() for p in model1.parameters()]
params2 = [p.detach() for p in model2.parameters()]

div_l2 = compute_gradient_divergence(params1, params2, metric="l2")
div_cosine = compute_gradient_divergence(params1, params2, metric="cosine")
div_wasserstein = compute_gradient_divergence(params1, params2, metric="wasserstein")

# Data divergence (between data distributions)
data1 = torch.randn(100, 13)
data2 = torch.randn(100, 13)

mmd = compute_mmd(data1, data2, kernel="rbf")
kl = compute_kl_divergence(data1, data2)
ks = compute_ks_distance(data1, data2)
```

**Available Divergence Metrics:**

1. **Gradient Divergence** (parameter-based):
   - L2: Euclidean distance between flattened parameters
   - Cosine: Angular distance between parameter vectors
   - Wasserstein: Optimal transport distance

2. **Data Divergence** (distribution-based):
   - MMD (Maximum Mean Discrepancy): Kernel-based distribution distance
   - KL Divergence: Information-theoretic divergence
   - KS Distance: Kolmogorov-Smirnov test statistic

### Fairness and Convergence Metrics

Evaluate model performance and fairness:

```python
from personalization.utils.metrics import (
    evaluate_per_client_performance,
    compute_fairness,
    compute_convergence_efficiency,
    summarize_results
)

# Per-client performance
per_client_metrics = evaluate_per_client_performance(
    model=model,
    test_dataloaders=test_dataloaders,  # One per client
    metric_fn=lambda pred, target: auc(pred, target)
)

# Fairness evaluation
fairness_score = compute_fairness(
    per_client_metrics=per_client_metrics,
    metric_type="min_max_ratio"  # Options: "variance", "min_max_ratio", "gini"
)

# Convergence efficiency
convergence = compute_convergence_efficiency(
    loss_history=metrics['round_losses'],
    target_efficiency=0.95
)

# Summary report
summary = summarize_results(per_client_metrics, metrics['round_losses'])
print(f"Mean AUC: {summary['mean_performance']:.4f}")
print(f"Fairness (Min/Max): {summary['fairness_min_max_ratio']:.4f}")
print(f"Convergence Speed: {summary['convergence_speed']} rounds")
```

## Example Usage

### Quick Start: Heart Disease Benchmark

```bash
cd /path/to/FLamby/personalization

# Run full benchmark
python benchmark_example.py --dataset heart_disease

# Run with debug mode (smaller dataset)
python benchmark_example.py --dataset heart_disease --debug
```

### Custom Training Script

```python
import torch
from flamby.datasets.fed_heart_disease import (
    FedHeartDisease, BaselineLoss, metric, BATCH_SIZE, NUM_CLIENTS
)
from personalization.models import FedBNHeartDiseaseBaseline
from personalization.strategies import HybridFedAvg

# Create dataloaders
train_loaders = [
    torch.utils.data.DataLoader(
        FedHeartDisease(center=i, train=True),
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    for i in range(NUM_CLIENTS)
]

# Create model and strategy
model = FedBNHeartDiseaseBaseline(input_dim=13, output_dim=1)
strategy = HybridFedAvg(
    training_dataloaders=train_loaders,
    model=model,
    loss=BaselineLoss(),
    optimizer_class=torch.optim.SGD,
    learning_rate=0.01,
    num_updates=100,
    nrounds=20,
    use_divergence_weighting=True,
    divergence_metric="l2"
)

# Train
final_model, metrics = strategy.run()

# Evaluate
from flamby.utils import evaluate_model_on_tests
test_loaders = [
    torch.utils.data.DataLoader(
        FedHeartDisease(center=i, train=False),
        batch_size=BATCH_SIZE
    )
    for i in range(NUM_CLIENTS)
]
results = evaluate_model_on_tests(final_model, test_loaders, metric)
print(results)
```

## Key Concepts

### FedBN (Federal Batch Normalization)

**Problem**: Batch normalization statistics accumulate global information during federated learning, violating client privacy and reducing fairness under non-IID data.

**Solution**: Each client maintains local batch normalization statistics (`track_running_stats=False`) while aggregating other parameters. This preserves:
- Local data distribution information
- Privacy (no BN statistics aggregated)
- Fairness (clients not affected by other client data)

**Configuration**:
```python
# In FedBN models
self.bn = nn.BatchNorm1d(size, track_running_stats=False)
```

### Divergence-Weighted Aggregation

**Problem**: In non-IID settings, averaging all client updates equally can be suboptimal because some clients may have very different data distributions.

**Solution**: Weight client contributions by inverse divergence from the global model:
- Low divergence (similar data) → high weight
- High divergence (different data) → low weight

**Formula**:
$$w_i = \frac{1/d_i}{\sum_j 1/d_j}$$

where $d_i$ is the divergence of client $i$ from global model.

### Non-IID Data

Medical datasets are naturally non-IID:
- Different hospitals collect different patient demographics
- Different imaging protocols across centers
- Different disease prevalence rates
- Different feature distributions

Personalization methods adapt to these differences rather than assuming uniform data.

## Performance Characteristics

### FedBN Benefits
- ✅ Maintains local data characteristics
- ✅ Improves fairness (min/max ratio)
- ✅ Reduces privacy leakage through BN statistics
- ✅ Often achieves similar global accuracy with better per-client fairness

### Hybrid Benefits
- ✅ Combines FedBN local adaptation with divergence weighting
- ✅ Further improves fairness under extreme non-IID
- ✅ Adaptive client contribution based on data alignment
- ✅ Maintains model interpretability

### Trade-offs
- ⚠️ Slightly slower convergence in IID settings
- ⚠️ Divergence computation adds communication overhead
- ⚠️ Local BN parameters require more client-side storage

## References

**Key Papers**:
1. FedBN: Federal-Learning on Non-IID Features via Batch Normalization (2021)
2. Personalized Federated Learning with Theoretical Guarantees (2020)
3. FedPer: Communication-Efficient Personalized Federated Learning (2021)

**Datasets**:
- Heart Disease (UCI ML Repository)
- TCGA-BRCA (Cancer Genomics)
- IXI Brain MRI (Medical Imaging)

## Future Extensions

Potential enhancements:

1. **FedPer**: Add private layers per client
2. **Implicit Regularization**: Add divergence penalty to local loss
3. **Adaptive Learning Rates**: Per-client learning rate tuning
4. **Communication Efficiency**: Parameter quantization and compression
5. **Privacy-Preserving Divergence**: Compute divergence without sharing gradients

## Contributing

To extend this framework:

1. Add new models to `models/fedbn_models.py` following the FedBNHeartDiseaseBaseline pattern
2. Add new divergence metrics to `utils/divergence.py`
3. Add new fairness metrics to `utils/metrics.py`
4. Create example benchmarks in `benchmark_example.py`

## License

Same license as parent FLamby repository.
