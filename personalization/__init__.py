"""
Personalization for Federated Learning

This package extends FLamby with personalization methods for medical FL,
including:

1. **FedBN** - Local Batch Normalization
   - Maintains local BN statistics during training
   - Handles feature distribution shifts between clients
   
2. **Hybrid Personalization** - Divergence-Based Aggregation
   - Weights client contributions by data distribution divergence
   - Ensures fair participation in aggregation
   
3. **Comprehensive Benchmarking**
   - Evaluates fairness and convergence across datasets
   - Supports multiple divergence metrics

Reference: "Benchmarking and Extending FLamby on Personalization Methods 
for Cross-Silo Federated Learning in Medicine"
"""

__version__ = "1.0.0"
__author__ = "Brady Hauglie"

from . import models
from . import strategies
from . import utils
from .models import (
    FedBNHeartDiseaseBaseline,
    FedBNTCGABaseline,
    FedBNIXISegmentation,
    HybridPersonalizationModel,
)
from .strategies import HybridFedAvg

__all__ = [
    "models",
    "strategies",
    "utils",
    "FedBNHeartDiseaseBaseline",
    "FedBNTCGABaseline",
    "FedBNIXISegmentation",
    "HybridPersonalizationModel",
    "HybridFedAvg",
]
