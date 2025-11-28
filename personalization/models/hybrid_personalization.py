"""
Hybrid Personalization Model

Combines FedBN (local batch normalization) with adaptive aggregation
based on data distribution divergence metrics.

This approach balances global knowledge sharing with local adaptation,
following the method described in the FLamby extension paper.
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional


class HybridPersonalizationModel(nn.Module):
    """
    A wrapper model that combines FedBN with adaptive aggregation.
    
    This model maintains:
    - Shared parameters for global knowledge
    - Local batch normalization for feature distribution adaptation
    - Per-client divergence-weighted aggregation
    
    Parameters:
    -----------
    base_model : nn.Module
        The underlying model with shared and local parameters
    use_divergence_weighting : bool
        Whether to use divergence-based weighting for aggregation
    """
    
    def __init__(self, base_model: nn.Module, use_divergence_weighting: bool = True):
        super(HybridPersonalizationModel, self).__init__()
        self.base_model = base_model
        self.use_divergence_weighting = use_divergence_weighting
        
        # Store divergence metrics per client
        self.client_divergences: Dict[int, float] = {}
    
    def forward(self, x):
        """Forward pass through the base model."""
        return self.base_model(x)
    
    def get_shared_parameters(self) -> List[torch.nn.Parameter]:
        """Get shared parameters for global aggregation."""
        if hasattr(self.base_model, 'get_shared_parameters'):
            return self.base_model.get_shared_parameters()
        else:
            # Fallback: return all parameters
            return list(self.base_model.parameters())
    
    def get_local_parameters(self) -> List[torch.nn.Parameter]:
        """Get local parameters that should NOT be aggregated."""
        if hasattr(self.base_model, 'get_local_parameters'):
            return self.base_model.get_local_parameters()
        else:
            # Fallback: return empty list
            return []
    
    def set_divergence_metric(self, client_id: int, divergence: float):
        """
        Set the divergence metric for a client.
        
        Parameters:
        -----------
        client_id : int
            Identifier for the client
        divergence : float
            Computed divergence metric (e.g., Wasserstein distance)
        """
        self.client_divergences[client_id] = divergence
    
    def get_aggregation_weight(self, client_id: int) -> float:
        """
        Compute aggregation weight for a client based on divergence.
        
        Clients with lower divergence (closer to global distribution)
        receive higher weights in aggregation.
        
        Parameters:
        -----------
        client_id : int
            Identifier for the client
            
        Returns:
        --------
        float
            Aggregation weight [0, 1]
        """
        if not self.use_divergence_weighting or client_id not in self.client_divergences:
            return 1.0 / max(1, len(self.client_divergences))
        
        divergence = self.client_divergences[client_id]
        
        # Inverse weighting: lower divergence -> higher weight
        # Using softmax-like approach
        all_divergences = list(self.client_divergences.values())
        
        # Compute inverse divergence scores
        eps = 1e-8
        inverse_div = 1.0 / (divergence + eps)
        sum_inverse = sum(1.0 / (d + eps) for d in all_divergences)
        
        return inverse_div / sum_inverse
    
    def get_aggregation_weights(self) -> Dict[int, float]:
        """Get aggregation weights for all clients."""
        return {
            client_id: self.get_aggregation_weight(client_id)
            for client_id in self.client_divergences.keys()
        }


class PersonalizationMixin:
    """
    Mixin class for adding personalization capabilities to existing models.
    
    Provides methods for computing divergence metrics and managing
    client-specific parameters.
    """
    
    @staticmethod
    def compute_gradient_divergence(
        local_gradient: torch.Tensor,
        global_gradient: torch.Tensor,
        metric: str = "l2"
    ) -> float:
        """
        Compute divergence between local and global gradients.
        
        Parameters:
        -----------
        local_gradient : torch.Tensor
            Gradient computed on local data
        global_gradient : torch.Tensor
            Global model gradient
        metric : str
            Divergence metric - "l2", "cosine", or "wasserstein"
            
        Returns:
        --------
        float
            Computed divergence value
        """
        if metric == "l2":
            return torch.norm(local_gradient - global_gradient).item()
        elif metric == "cosine":
            # Compute cosine distance (1 - cosine similarity)
            similarity = torch.nn.functional.cosine_similarity(
                local_gradient.flatten().unsqueeze(0),
                global_gradient.flatten().unsqueeze(0)
            )
            return (1 - similarity).item()
        elif metric == "wasserstein":
            # Simplified Wasserstein distance using mean squared error
            return torch.mean((local_gradient - global_gradient) ** 2).item()
        else:
            raise ValueError(f"Unknown metric: {metric}")
    
    @staticmethod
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
            Local client data batch
        global_data : torch.Tensor
            Global (pooled) data batch
        metric : str
            Divergence metric - "mmd", "kl", or "ks"
            
        Returns:
        --------
        float
            Computed divergence value
        """
        if metric == "mmd":
            # Maximum Mean Discrepancy
            return PersonalizationMixin._compute_mmd(local_data, global_data)
        elif metric == "kl":
            # Kullback-Leibler divergence
            return PersonalizationMixin._compute_kl_divergence(local_data, global_data)
        else:
            raise ValueError(f"Unknown metric: {metric}")
    
    @staticmethod
    def _compute_mmd(x: torch.Tensor, y: torch.Tensor, kernel: str = "rbf") -> float:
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
        x_mean = x.mean(dim=0)
        y_mean = y.mean(dim=0)
        
        if kernel == "rbf":
            # RBF kernel MMD
            sigma = 1.0
            mmd = torch.exp(-torch.norm(x_mean - y_mean) ** 2 / (2 * sigma ** 2))
            return (1.0 - mmd).item()
        else:  # linear
            return torch.norm(x_mean - y_mean).item()
    
    @staticmethod
    def _compute_kl_divergence(x: torch.Tensor, y: torch.Tensor) -> float:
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
        x_mean, x_var = x.mean(dim=0), x.var(dim=0)
        y_mean, y_var = y.mean(dim=0), y.var(dim=0)
        
        eps = 1e-8
        kl = (x_var + (x_mean - y_mean) ** 2) / (y_var + eps) - 1 - torch.log(x_var / (y_var + eps))
        return kl.mean().item()
