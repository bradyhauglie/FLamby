"""
Divergence Metrics

Implementations of various divergence measures for FL.
"""

import torch
import torch.nn as nn
from typing import Tuple
import numpy as np


def compute_gradient_divergence(
    local_gradient,
    global_gradient,
    metric: str = "l2"
) -> float:
    """
    Compute divergence between local and global gradients.
    
    Parameters:
    -----------
    local_gradient : torch.Tensor or list of torch.Tensor
        Gradient computed on local data
    global_gradient : torch.Tensor or list of torch.Tensor
        Global model gradient
    metric : str
        Divergence metric - "l2", "cosine", or "wasserstein"
        
    Returns:
    --------
    float
        Computed divergence value
    """
    # Handle list of tensors (model parameters)
    if isinstance(local_gradient, list):
        local_flat = torch.cat([p.flatten() for p in local_gradient])
        global_flat = torch.cat([p.flatten() for p in global_gradient])
    else:
        local_flat = local_gradient.flatten()
        global_flat = global_gradient.flatten()
    
    if metric == "l2":
        return torch.norm(local_flat - global_flat).item()
    elif metric == "cosine":
        # Compute cosine distance (1 - cosine similarity)
        similarity = torch.nn.functional.cosine_similarity(
            local_flat.unsqueeze(0),
            global_flat.unsqueeze(0)
        )
        return (1 - similarity).item()
    elif metric == "wasserstein":
        # Simplified Wasserstein distance
        return torch.mean((local_flat - global_flat) ** 2).item()
    else:
        raise ValueError(f"Unknown metric: {metric}")


def compute_data_divergence(
    local_data: torch.Tensor,
    global_data: torch.Tensor,
    metric: str = "mmd"
) -> float:
    """
    Compute divergence between local and global data distributions.
    
    Parameters:
    -----------
    local_data : torch.Tensor
        Local client data
    global_data : torch.Tensor
        Global (pooled) data
    metric : str
        Divergence metric - "mmd", "kl", or "ks"
        
    Returns:
    --------
    float
        Computed divergence value
    """
    if metric == "mmd":
        return compute_mmd(local_data, global_data)
    elif metric == "kl":
        return compute_kl_divergence(local_data, global_data)
    elif metric == "ks":
        return compute_ks_distance(local_data, global_data)
    else:
        raise ValueError(f"Unknown metric: {metric}")


def compute_mmd(x: torch.Tensor, y: torch.Tensor, kernel: str = "rbf") -> float:
    """
    Compute Maximum Mean Discrepancy (MMD) between two datasets.
    
    Parameters:
    -----------
    x : torch.Tensor
        First dataset
    y : torch.Tensor
        Second dataset
    kernel : str
        Kernel type - "rbf" or "linear"
        
    Returns:
    --------
    float
        MMD value
    """
    x = x.view(x.size(0), -1)  # Flatten if needed
    y = y.view(y.size(0), -1)
    
    x_mean = x.mean(dim=0)
    y_mean = y.mean(dim=0)
    
    if kernel == "rbf":
        # RBF kernel MMD
        sigma = 1.0
        mmd = torch.exp(-torch.norm(x_mean - y_mean) ** 2 / (2 * sigma ** 2))
        return (1.0 - mmd).item()
    else:  # linear
        return torch.norm(x_mean - y_mean).item()


def compute_kl_divergence(x: torch.Tensor, y: torch.Tensor) -> float:
    """
    Compute approximate KL divergence using mean and variance.
    
    Parameters:
    -----------
    x : torch.Tensor
        First dataset
    y : torch.Tensor
        Second dataset
        
    Returns:
    --------
    float
        Approximate KL divergence
    """
    x = x.view(x.size(0), -1)
    y = y.view(y.size(0), -1)
    
    x_mean, x_var = x.mean(dim=0), x.var(dim=0)
    y_mean, y_var = y.mean(dim=0), y.var(dim=0)
    
    eps = 1e-8
    kl = (x_var + (x_mean - y_mean) ** 2) / (y_var + eps) - 1 - torch.log(x_var / (y_var + eps))
    return kl.mean().item()


def compute_ks_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    """
    Compute Kolmogorov-Smirnov distance between two datasets.
    
    Parameters:
    -----------
    x : torch.Tensor
        First dataset
    y : torch.Tensor
        Second dataset
        
    Returns:
    --------
    float
        KS distance value
    """
    # Flatten and convert to numpy
    x_flat = x.view(-1).cpu().numpy()
    y_flat = y.view(-1).cpu().numpy()
    
    # Sort both arrays
    x_sorted = np.sort(x_flat)
    y_sorted = np.sort(y_flat)
    
    # Compute ECDF
    x_ecdf = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
    y_ecdf = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
    
    # KS distance
    max_diff = 0.0
    for x_val, y_val in zip(x_sorted, y_sorted):
        x_cdf = np.sum(x_sorted <= x_val) / len(x_sorted)
        y_cdf = np.sum(y_sorted <= x_val) / len(y_sorted)
        max_diff = max(max_diff, abs(x_cdf - y_cdf))
    
    return max_diff
