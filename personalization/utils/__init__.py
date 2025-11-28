"""
Personalization Utilities

Helper functions and utilities for personalization methods.
"""

from .metrics import (
    compute_fairness,
    compute_convergence_efficiency,
    evaluate_per_client_performance,
    summarize_results,
)
from .divergence import (
    compute_gradient_divergence,
    compute_data_divergence,
    compute_mmd,
    compute_kl_divergence,
    compute_ks_distance,
)

__all__ = [
    # Metrics
    "compute_fairness",
    "compute_convergence_efficiency",
    "evaluate_per_client_performance",
    "summarize_results",
    # Divergence
    "compute_gradient_divergence",
    "compute_data_divergence",
    "compute_mmd",
    "compute_kl_divergence",
    "compute_ks_distance",
]
