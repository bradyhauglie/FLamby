# Personalization Framework - Benchmarks & Datasets

Comprehensive infrastructure for running federated learning personalization experiments across multiple datasets using FLamby.

## Overview

The **benchmarks** and **datasets** directories provide:

### `datasets/` - Dataset Management
- **Wrappers**: Unified interface for FLamby datasets (Heart Disease, TCGA-BRCA, IXI)
- **Configurations**: Dataset-specific hyperparameters, batch sizes, and metrics
- **Factory Functions**: Easy dataset instantiation and configuration

### `benchmarks/` - Benchmark Infrastructure
- **Strategy Comparison**: Compare multiple FL strategies simultaneously
- **Divergence Metrics**: Evaluate impact of different divergence computation methods
- **Hyperparameter Search**: Systematic grid search over parameter spaces
- **Multi-Dataset Runner**: Execute comprehensive benchmarks across all datasets

## Quick Start

### 1. Load a Dataset

```python
from personalization.datasets import get_dataset_wrapper

# Create dataset wrapper
dataset = get_dataset_wrapper("heart_disease", batch_size=32, debug=False)

# Get data loaders
train_loaders = dataset.get_train_loaders()      # List of dataloaders per client
test_loaders = dataset.get_test_loaders()        # Per-client test sets
pooled_test = dataset.get_pooled_test_loader()   # Pooled test set

# Get loss and metric functions
loss_fn = dataset.get_loss_fn()
metric_fn = dataset.get_metric_fn()
```

### 2. Get Dataset Configuration

```python
from personalization.datasets import get_dataset_config, print_dataset_configs

# Get config for specific dataset
config = get_dataset_config("heart_disease")
print(f"Learning rates: {config['learning_rates']}")
print(f"Number of clients: {config['num_clients']}")

# Print all available datasets
print_dataset_configs()
```

### 3. Compare Strategies

```python
from personalization.benchmarks import compare_strategies_on_dataset
from personalization.models.fedbn_models import FedBNHeartDiseaseBaseline
from personalization.strategies.hybrid_fed_avg import HybridFedAvg

# Define strategies
strategies = {
    "fedbn": {
        "model": FedBNHeartDiseaseBaseline(use_batch_norm=True),
        "loss_fn": ...,
        "strategy": HybridFedAvg(..., use_divergence_weighting=False),
    },
    "hybrid": {
        "model": HybridPersonalizationModel(...),
        "loss_fn": ...,
        "strategy": HybridFedAvg(..., use_divergence_weighting=True),
    }
}

# Compare
results = compare_strategies_on_dataset(
    strategies,
    train_loaders,
    test_loaders,
    metric_fn,
    num_rounds=10
)
```

### 4. Run Multi-Dataset Benchmark

```bash
# Benchmark on Heart Disease (debug mode)
python personalization/benchmarks/benchmark_all_datasets.py \
    --datasets heart_disease \
    --num_rounds 5 \
    --debug

# Benchmark on multiple datasets
python personalization/benchmarks/benchmark_all_datasets.py \
    --datasets heart_disease tcga_brca ixi \
    --num_rounds 10 \
    --output /tmp/benchmark_results.json

# Benchmark with custom client count
python personalization/benchmarks/benchmark_all_datasets.py \
    --datasets tcga_brca \
    --num_clients 6 \
    --num_rounds 20
```

## Datasets Module

### Available Datasets

#### 1. Heart Disease
- **Task**: Binary classification (heart disease prediction)
- **Clients**: 4 hospitals
- **Features**: 13 clinical features
- **Size**: ~500-1000 samples per client
- **Batch Size**: 32 (debug: 8)
- **Learning Rates**: [0.001, 0.01, 0.1]

#### 2. TCGA-BRCA (Breast Cancer)
- **Task**: Binary classification (cancer classification)
- **Clients**: 12 institutions
- **Features**: 39 genomic features
- **Size**: ~500-5000 samples per client
- **Batch Size**: 64 (debug: 16)
- **Learning Rates**: [0.001, 0.01, 0.1]

#### 3. IXI (Brain MRI)
- **Task**: Segmentation (ventricle segmentation)
- **Clients**: 3 scanners/sites
- **Input Shape**: (1, 64, 64) - 2D slices
- **Size**: ~1000-5000 samples per client
- **Batch Size**: 4 (debug: 2)
- **Learning Rates**: [0.0001, 0.001, 0.01]

### Dataset Wrapper API

All dataset wrappers implement `PersonalizedDatasetWrapper` interface:

```python
class PersonalizedDatasetWrapper(ABC):
    def get_train_loaders(self) -> List[DataLoader]
    def get_test_loaders(self) -> List[DataLoader]
    def get_pooled_test_loader(self) -> DataLoader
    def get_metric_fn(self)
    def get_loss_fn(self)
```

### Configuration Structure

```python
DATASET_CONFIG = {
    "name": "dataset_name",
    "description": "...",
    "num_clients": 4,
    "input_size": 13,
    "batch_size": 32,
    "debug_batch_size": 8,
    "learning_rates": [0.001, 0.01, 0.1],
    "divergence_metrics": ["l2", "cosine"],
    "hyperparameter_search": {
        "learning_rate": [0.001, 0.005, 0.01],
        "local_epochs": [1, 3, 5],
        "batch_size": [8, 16, 32],
    }
}
```

## Benchmarks Module

### Available Functions

#### 1. `compare_strategies_on_dataset()`
Compare multiple strategies on the same dataset.

```python
def compare_strategies_on_dataset(
    strategies_dict: Dict[str, Any],        # Strategy configurations
    dataset_loader,                          # Training data
    test_loaders,                            # Test data
    metric_fn,                               # Evaluation metric
    num_rounds: int = 10,
    device: str = "cpu"
) -> Dict[str, Any]
```

**Returns**: Results with loss history and final metrics per strategy

**Example**:
```python
results = compare_strategies_on_dataset(
    strategies={
        "fedbn": {"model": ..., "loss_fn": ..., "strategy": ...},
        "hybrid": {"model": ..., "loss_fn": ..., "strategy": ...},
    },
    dataset_loader=train_loaders,
    test_loaders=test_loaders,
    metric_fn=metric_fn,
    num_rounds=20
)

# Access results
print(f"FedBN final loss: {results['fedbn']['final_loss']}")
print(f"Hybrid final loss: {results['hybrid']['final_loss']}")
```

#### 2. `benchmark_divergence_metrics()`
Benchmark different divergence metrics.

```python
def benchmark_divergence_metrics(
    model,                                   # Base model
    dataset_loaders,                         # Federated dataloaders
    divergence_metrics: List[str],          # ["l2", "cosine", "wasserstein", "mmd", "kl", "ks"]
    num_rounds: int = 5,
    device: str = "cpu"
) -> Dict[str, Any]
```

**Returns**: Loss history and divergence values for each metric

**Example**:
```python
results = benchmark_divergence_metrics(
    model=model,
    dataset_loaders=train_loaders,
    divergence_metrics=["l2", "cosine", "wasserstein"],
    num_rounds=10
)

# Compare metrics
for metric_name, metrics in results.items():
    print(f"{metric_name}: {metrics['divergence_values']}")
```

#### 3. `benchmark_hyperparameters()`
Systematic hyperparameter grid search.

```python
def benchmark_hyperparameters(
    model,                                   # Base model
    dataset_loaders,                         # Federated dataloaders
    hyperparams: Dict[str, List],           # Parameter grids
    num_rounds: int = 5,
    device: str = "cpu"
) -> Dict[str, Any]
```

**Returns**: Results for each hyperparameter combination

**Example**:
```python
results = benchmark_hyperparameters(
    model=model,
    dataset_loaders=train_loaders,
    hyperparams={
        "learning_rate": [0.001, 0.01, 0.1],
        "local_epochs": [1, 3, 5],
    },
    num_rounds=5
)

# Find best configuration
best_config = max(results.items(), key=lambda x: x[1]['final_metrics'])
print(f"Best config: {best_config[0]}")
```

### Benchmark Runner

#### `benchmark_all_datasets.py`
Comprehensive runner for all datasets comparing all strategies.

**Usage**:
```bash
# Basic run on Heart Disease (debug mode)
python personalization/benchmarks/benchmark_all_datasets.py \
    --datasets heart_disease \
    --debug

# Full benchmarks on multiple datasets
python personalization/benchmarks/benchmark_all_datasets.py \
    --datasets heart_disease tcga_brca ixi \
    --num_rounds 10 \
    --output /tmp/results.json

# Subset of clients
python personalization/benchmarks/benchmark_all_datasets.py \
    --datasets tcga_brca \
    --num_clients 6 \
    --num_rounds 20
```

**Options**:
- `--datasets`: Datasets to benchmark (can specify multiple)
- `--num_rounds`: FL rounds per dataset (default: 5)
- `--num_clients`: Limit number of clients (default: all)
- `--debug`: Use debug mode (smaller, faster)
- `--device`: Device to use (cpu/cuda)
- `--output`: JSON file to save results

## Architecture

### Dataset Module Structure
```
personalization/datasets/
├── __init__.py           # Main module with wrappers
├── configs.py            # Dataset configurations
├── HeartDiseaseDataset   # Heart Disease wrapper
├── TcgaBrcaDataset       # TCGA-BRCA wrapper
├── IXIDataset            # IXI wrapper
└── get_dataset_wrapper() # Factory function
```

### Benchmarks Module Structure
```
personalization/benchmarks/
├── __init__.py                    # Module exports
├── compare_strategies.py          # Strategy comparison functions
└── benchmark_all_datasets.py      # Multi-dataset runner
```

## Example Workflows

### Workflow 1: Quick Validation (Debug Mode)
```python
from personalization.datasets import get_dataset_wrapper
from personalization.benchmarks import compare_strategies_on_dataset

# Load dataset (small, fast)
dataset = get_dataset_wrapper("heart_disease", debug=True)
train_loaders = dataset.get_train_loaders()
test_loaders = dataset.get_test_loaders()

# Compare strategies quickly
results = compare_strategies_on_dataset(
    strategies={...},
    dataset_loader=train_loaders,
    test_loaders=test_loaders,
    metric_fn=dataset.get_metric_fn(),
    num_rounds=2  # Just 2 rounds
)
```

### Workflow 2: Hyperparameter Optimization
```python
from personalization.benchmarks import benchmark_hyperparameters
from personalization.datasets import get_dataset_config

# Get configuration
config = get_dataset_config("heart_disease")

# Grid search
results = benchmark_hyperparameters(
    model=model,
    dataset_loaders=train_loaders,
    hyperparams=config["hyperparameter_search"],
    num_rounds=10
)

# Find best parameters
best_params = max(results.items(), key=lambda x: x[1]["final_loss"])
```

### Workflow 3: Multi-Dataset Benchmark
```bash
# Run comprehensive benchmarks
python personalization/benchmarks/benchmark_all_datasets.py \
    --datasets heart_disease tcga_brca ixi \
    --num_rounds 20 \
    --output /tmp/comprehensive_results.json
```

## Integration with Personalization Framework

The datasets and benchmarks modules integrate seamlessly with:

- **Models** (`personalization/models/`):
  - `FedBNHeartDiseaseBaseline`, `FedBNTCGABaseline`, `FedBNIXISegmentation`
  - `HybridPersonalizationModel` wrapper

- **Strategies** (`personalization/strategies/`):
  - `HybridFedAvg` - Main FL strategy with divergence weighting

- **Utils** (`personalization/utils/`):
  - `divergence.py` - Divergence metrics (L2, cosine, Wasserstein, MMD, KL, KS)
  - `metrics.py` - Fairness and convergence metrics

## Output Format

### JSON Results Structure
```json
{
  "timestamp": "2024-01-15T10:30:45.123456",
  "config": {
    "datasets": ["heart_disease"],
    "num_rounds": 5,
    "debug": false
  },
  "results": {
    "heart_disease": {
      "dataset": "heart_disease",
      "num_rounds": 5,
      "num_clients": 4,
      "strategies": {
        "fedbn": {
          "loss_history": [0.5, 0.45, 0.42, 0.40, 0.39],
          "final_loss": 0.39,
          "mean_loss": 0.43,
          "metrics": {"auc": 0.75, "accuracy": 0.72}
        },
        "hybrid_personalization": {
          "loss_history": [0.51, 0.46, 0.43, 0.41, 0.40],
          "final_loss": 0.40,
          "mean_loss": 0.44,
          "metrics": {"auc": 0.74, "accuracy": 0.71}
        }
      }
    }
  }
}
```

## Tips & Best Practices

1. **Start with Debug Mode**: Use `--debug` to quickly validate setup
2. **CPU vs GPU**: Most models fit in GPU memory; use `--device cuda` if available
3. **Client Subsets**: Use `--num_clients` to test on subsets before full runs
4. **Results Storage**: Always save results with `--output` for analysis
5. **Reproducibility**: Set random seeds before running experiments

## Troubleshooting

### Dataset Not Available
If a dataset throws ImportError, it may not be installed:
```bash
# Install via FLamby
python -c "from flamby.datasets.fed_heart_disease import FedHeartDisease"
```

### Batch Size Issues
The framework handles batch size automatically but respects minimums:
- Minimum batch size: 2 (for batch norm)
- Use `drop_last=True` on small datasets

### Memory Issues
- Reduce batch size: `batch_size=8`
- Use debug mode: `--debug`
- Reduce num_rounds or num_clients

## Contributing

To add a new dataset:

1. Create wrapper class in `datasets/__init__.py`
2. Add configuration in `datasets/configs.py`
3. Register in `get_dataset_wrapper()` function
4. Test with comparison benchmarks

## References

- FLamby: https://github.com/owkin/FLamby
- Personalization Paper: See `FLambyExtension.pdf`
- Divergence Metrics: `personalization/utils/divergence.py`
- Fairness Metrics: `personalization/utils/metrics.py`
