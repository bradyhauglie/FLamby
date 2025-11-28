"""
Dataset-specific configurations for personalization experiments.

Defines hyperparameters, model configurations, and benchmark settings
for each supported dataset.
"""

from typing import Dict, Any


# ============================================================================
# Heart Disease Configuration
# ============================================================================

HEART_DISEASE_CONFIG = {
    "name": "heart_disease",
    "description": "Federated Heart Disease prediction (tabular, 4 hospitals)",
    "input_size": 13,
    "output_size": 1,
    "num_clients": 4,
    "num_features": 13,
    "task_type": "classification",
    "batch_size": 32,
    "debug_batch_size": 8,
    "learning_rates": [0.001, 0.01, 0.1],
    "num_rounds": 5,
    "local_epochs": 5,
    "divergence_metrics": ["l2", "cosine", "wasserstein"],
    "model_params": {
        "input_size": 13,
        "hidden_size": 64,
        "output_size": 1,
        "use_batch_norm": True,
    },
    "hyperparameter_search": {
        "learning_rate": [0.001, 0.005, 0.01],
        "local_epochs": [1, 3, 5],
        "batch_size": [8, 16, 32],
    },
}


# ============================================================================
# TCGA-BRCA Configuration
# ============================================================================

TCGA_BRCA_CONFIG = {
    "name": "tcga_brca",
    "description": "TCGA Breast Cancer genomic data (tabular, ~12 hospitals)",
    "input_size": 39,
    "output_size": 1,
    "num_clients": 12,
    "num_features": 39,
    "task_type": "classification",
    "batch_size": 64,
    "debug_batch_size": 16,
    "learning_rates": [0.001, 0.01, 0.1],
    "num_rounds": 10,
    "local_epochs": 5,
    "divergence_metrics": ["l2", "cosine", "mmd"],
    "model_params": {
        "input_size": 39,
        "hidden_size": 128,
        "output_size": 1,
        "use_batch_norm": True,
    },
    "hyperparameter_search": {
        "learning_rate": [0.001, 0.005, 0.01],
        "local_epochs": [1, 3, 5],
        "batch_size": [32, 64, 128],
    },
}


# ============================================================================
# IXI Configuration
# ============================================================================

IXI_CONFIG = {
    "name": "ixi",
    "description": "IXI brain MRI segmentation (images, 3 scanners)",
    "input_shape": (1, 64, 64),
    "output_size": 1,
    "num_clients": 3,
    "task_type": "segmentation",
    "batch_size": 4,
    "debug_batch_size": 2,
    "learning_rates": [0.0001, 0.001, 0.01],
    "num_rounds": 5,
    "local_epochs": 3,
    "divergence_metrics": ["l2", "cosine"],
    "model_params": {
        "input_channels": 1,
        "output_channels": 1,
        "use_batch_norm": True,
    },
    "hyperparameter_search": {
        "learning_rate": [0.0001, 0.0005, 0.001],
        "local_epochs": [1, 2, 3],
        "batch_size": [2, 4, 8],
    },
}


# ============================================================================
# Configuration Registry
# ============================================================================

DATASET_CONFIGS: Dict[str, Dict[str, Any]] = {
    "heart_disease": HEART_DISEASE_CONFIG,
    "tcga_brca": TCGA_BRCA_CONFIG,
    "ixi": IXI_CONFIG,
}


def get_dataset_config(dataset_name: str) -> Dict[str, Any]:
    """
    Get configuration for a dataset.
    
    Parameters:
    -----------
    dataset_name : str
        Name of dataset ("heart_disease", "tcga_brca", "ixi")
    
    Returns:
    --------
    Dict[str, Any]
        Configuration dictionary
    """
    dataset_name = dataset_name.lower().replace("-", "_")
    
    if dataset_name not in DATASET_CONFIGS:
        available = ", ".join(DATASET_CONFIGS.keys())
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {available}")
    
    return DATASET_CONFIGS[dataset_name].copy()


def get_all_dataset_configs() -> Dict[str, Dict[str, Any]]:
    """Get all dataset configurations."""
    return {k: v.copy() for k, v in DATASET_CONFIGS.items()}


def print_dataset_configs():
    """Print all available dataset configurations."""
    print("\n" + "=" * 80)
    print("Available Dataset Configurations".center(80))
    print("=" * 80 + "\n")
    
    for dataset_name, config in DATASET_CONFIGS.items():
        print(f"📊 {config['name'].upper()}")
        print(f"   Description: {config['description']}")
        print(f"   Clients: {config['num_clients']}")
        print(f"   Task: {config['task_type']}")
        
        if "input_size" in config:
            print(f"   Input size: {config['input_size']}")
        elif "input_shape" in config:
            print(f"   Input shape: {config['input_shape']}")
        
        print(f"   Batch size: {config['batch_size']} (debug: {config['debug_batch_size']})")
        print(f"   Learning rates: {config['learning_rates']}")
        print(f"   Divergence metrics: {config['divergence_metrics']}")
        print()
