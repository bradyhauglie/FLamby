"""
Benchmark Module for Personalization Methods

Contains various benchmark scripts for evaluating personalization strategies
across different datasets and configurations.

Main Functions:
- compare_strategies_on_dataset: Compare multiple strategies
- benchmark_divergence_metrics: Evaluate different divergence metrics
- benchmark_hyperparameters: Grid search over hyperparameter space
"""

from .compare_strategies import (
    compare_strategies_on_dataset,
    benchmark_divergence_metrics,
    benchmark_hyperparameters,
)

__all__ = [
    "compare_strategies_on_dataset",
    "benchmark_divergence_metrics",
    "benchmark_hyperparameters",
]
