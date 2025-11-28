"""
Fairness and Performance Metrics

Metrics for evaluating personalization methods in federated learning.
"""

import numpy as np
import torch
from typing import List, Dict
from sklearn.metrics import roc_auc_score, accuracy_score


def compute_fairness(
    per_client_metrics: Dict[int, float],
    metric_type: str = "variance"
) -> float:
    """
    Compute fairness metric across clients.
    
    Parameters:
    -----------
    per_client_metrics : Dict[int, float]
        Dictionary mapping client ID to their performance metric
    metric_type : str
        Type of fairness metric:
        - "variance": variance of metrics across clients (lower is fairer)
        - "min_max_ratio": ratio of min to max metrics (higher is fairer)
        - "gini": Gini coefficient (lower is fairer)
        
    Returns:
    --------
    float
        Fairness metric value
    """
    metrics = list(per_client_metrics.values())
    
    if not metrics:
        return 0.0
    
    if metric_type == "variance":
        # Lower variance = higher fairness
        return np.var(metrics)
    
    elif metric_type == "min_max_ratio":
        # Higher ratio = higher fairness
        min_metric = np.min(metrics)
        max_metric = np.max(metrics)
        if max_metric == 0:
            return 1.0
        return min_metric / max_metric
    
    elif metric_type == "gini":
        # Gini coefficient (0 = perfect fairness)
        sorted_metrics = np.sort(metrics)
        n = len(metrics)
        cumsum = np.cumsum(sorted_metrics)
        gini = (2 * np.sum((n + 1 - np.arange(1, n + 1)) * sorted_metrics)) / (n * np.sum(sorted_metrics)) - 1
        return gini
    
    else:
        raise ValueError(f"Unknown fairness metric: {metric_type}")


def compute_convergence_efficiency(
    round_losses: List[float],
    metric_type: str = "speed"
) -> float:
    """
    Compute convergence efficiency metrics.
    
    Parameters:
    -----------
    round_losses : List[float]
        List of losses per round
    metric_type : str
        Type of efficiency metric:
        - "speed": rounds to reach 95% of final loss
        - "stability": coefficient of variation of losses
        - "final_loss": final loss value
        
    Returns:
    --------
    float
        Efficiency metric value
    """
    if not round_losses:
        return 0.0
    
    if metric_type == "speed":
        # Number of rounds to reach 95% convergence
        final_loss = round_losses[-1]
        target_loss = final_loss + 0.05 * (round_losses[0] - final_loss)
        
        for i, loss in enumerate(round_losses):
            if loss <= target_loss:
                return i + 1
        return len(round_losses)
    
    elif metric_type == "stability":
        # Coefficient of variation (lower = more stable)
        mean_loss = np.mean(round_losses)
        std_loss = np.std(round_losses)
        if mean_loss == 0:
            return 0.0
        return std_loss / mean_loss
    
    elif metric_type == "final_loss":
        return round_losses[-1]
    
    else:
        raise ValueError(f"Unknown efficiency metric: {metric_type}")


def evaluate_per_client_performance(
    predictions: Dict[int, np.ndarray],
    labels: Dict[int, np.ndarray],
    task_type: str = "classification"
) -> Dict[int, float]:
    """
    Evaluate performance for each client.
    
    Parameters:
    -----------
    predictions : Dict[int, np.ndarray]
        Dictionary mapping client ID to predictions
    labels : Dict[int, np.ndarray]
        Dictionary mapping client ID to labels
    task_type : str
        Task type: "classification" or "regression"
        
    Returns:
    --------
    Dict[int, float]
        Dictionary mapping client ID to performance metric
    """
    results = {}
    
    for client_id in predictions:
        preds = predictions[client_id]
        true_labels = labels[client_id]

        # Convert torch tensors to numpy if needed
        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        if isinstance(true_labels, torch.Tensor):
            true_labels = true_labels.detach().cpu().numpy()
        
        if task_type == "classification":
            # Use AUC for binary classification
            if len(np.unique(true_labels)) == 2:
                try:
                    auc = roc_auc_score(true_labels, preds)
                    results[client_id] = auc
                except:
                    # Fallback to accuracy
                    binary_preds = (preds > 0.5).astype(int)
                    acc = accuracy_score(true_labels, binary_preds)
                    results[client_id] = acc
            else:
                # Multi-class: use accuracy
                class_preds = np.argmax(preds, axis=1)
                acc = accuracy_score(true_labels, class_preds)
                results[client_id] = acc
        
        else:  # regression
            # Use R² or MSE
            mse = np.mean((preds - true_labels) ** 2)
            results[client_id] = -mse  # Negative so higher is better
    
    return results


def summarize_results(
    per_client_metrics: Dict[int, float],
    round_losses: List[float],
) -> Dict:
    """
    Summarize all metrics into a results dictionary.
    
    Parameters:
    -----------
    per_client_metrics : Dict[int, float]
        Per-client performance metrics
    round_losses : List[float]
        Training loss per round
        
    Returns:
    --------
    Dict
        Comprehensive results summary
    """
    return {
        "mean_performance": np.mean(list(per_client_metrics.values())),
        "std_performance": np.std(list(per_client_metrics.values())),
        "min_performance": np.min(list(per_client_metrics.values())),
        "max_performance": np.max(list(per_client_metrics.values())),
        "fairness_variance": compute_fairness(per_client_metrics, "variance"),
        "fairness_min_max_ratio": compute_fairness(per_client_metrics, "min_max_ratio"),
        "convergence_speed": compute_convergence_efficiency(round_losses, "speed"),
        "convergence_stability": compute_convergence_efficiency(round_losses, "stability"),
        "final_loss": round_losses[-1] if round_losses else None,
        "num_rounds": len(round_losses),
    }
