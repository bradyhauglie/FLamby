"""
Dataset module for personalization experiments.

Provides dataset wrappers and configurations for working with
FLamby federated datasets in personalization research.

Main Components:
- PersonalizedDatasetWrapper: Abstract base class for dataset wrappers
- HeartDiseaseDataset: Heart Disease dataset wrapper
- TcgaBrcaDataset: TCGA-BRCA dataset wrapper  
- IXIDataset: IXI brain MRI dataset wrapper
- get_dataset_wrapper(): Factory function for getting dataset wrappers
- DATASET_CONFIGS: Configuration registry for all datasets
- get_dataset_config(): Get configuration for specific dataset

Example Usage:
    # Get dataset wrapper
    dataset = get_dataset_wrapper("heart_disease", batch_size=32)
    train_loaders = dataset.get_train_loaders()
    test_loaders = dataset.get_test_loaders()
    metric_fn = dataset.get_metric_fn()
    
    # Get dataset configuration
    config = get_dataset_config("heart_disease")
    print(f"Learning rates: {config['learning_rates']}")
"""

import torch
from typing import Tuple, Optional, Dict, Any, List
from abc import ABC, abstractmethod


class PersonalizedDatasetWrapper(ABC):
    """
    Abstract base class for personalized dataset wrappers.
    
    Provides a common interface for working with federated datasets
    in personalization experiments.
    """
    
    @abstractmethod
    def get_train_loaders(self) -> List[torch.utils.data.DataLoader]:
        """Get training data loaders for all clients."""
        pass
    
    @abstractmethod
    def get_test_loaders(self) -> List[torch.utils.data.DataLoader]:
        """Get test data loaders for all clients."""
        pass
    
    @abstractmethod
    def get_pooled_test_loader(self) -> torch.utils.data.DataLoader:
        """Get pooled test data loader."""
        pass
    
    @abstractmethod
    def get_metric_fn(self):
        """Get evaluation metric function."""
        pass
    
    @abstractmethod
    def get_loss_fn(self):
        """Get loss function."""
        pass


class HeartDiseaseDataset(PersonalizedDatasetWrapper):
    """
    Wrapper for Heart Disease dataset.
    """
    
    def __init__(self, batch_size: int = 32, debug: bool = False):
        """
        Initialize Heart Disease dataset wrapper.
        
        Parameters:
        -----------
        batch_size : int
            Batch size for data loaders
        debug : bool
            Whether to use debug mode (smaller dataset)
        """
        from flamby.datasets.fed_heart_disease import (
            FedHeartDisease,
            BaselineLoss,
            metric,
            NUM_CLIENTS,
            BATCH_SIZE
        )
        
        self.batch_size = batch_size
        self.debug = debug
        self.num_clients = NUM_CLIENTS
        self.loss_fn = BaselineLoss()
        self.metric_fn = metric
        self.FedHeartDisease = FedHeartDisease
        
    def get_train_loaders(self) -> List[torch.utils.data.DataLoader]:
        """Get training data loaders for all clients."""
        return [
            torch.utils.data.DataLoader(
                self.FedHeartDisease(center=i, train=True, pooled=False, debug=self.debug),
                batch_size=max(2, self.batch_size // 4),
                shuffle=True,
                num_workers=0,
                drop_last=True
            )
            for i in range(self.num_clients)
        ]
    
    def get_test_loaders(self) -> List[torch.utils.data.DataLoader]:
        """Get test data loaders for all clients."""
        return [
            torch.utils.data.DataLoader(
                self.FedHeartDisease(center=i, train=False, pooled=False, debug=self.debug),
                batch_size=max(2, self.batch_size // 4),
                shuffle=False,
                num_workers=0
            )
            for i in range(self.num_clients)
        ]
    
    def get_pooled_test_loader(self) -> torch.utils.data.DataLoader:
        """Get pooled test data loader."""
        return torch.utils.data.DataLoader(
            self.FedHeartDisease(train=False, pooled=True, debug=self.debug),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0
        )
    
    def get_metric_fn(self):
        """Get evaluation metric function."""
        return self.metric_fn
    
    def get_loss_fn(self):
        """Get loss function."""
        return self.loss_fn


class TcgaBrcaDataset(PersonalizedDatasetWrapper):
    """
    Wrapper for TCGA-BRCA dataset.
    """
    
    def __init__(self, batch_size: int = 32, debug: bool = False):
        """
        Initialize TCGA-BRCA dataset wrapper.
        
        Parameters:
        -----------
        batch_size : int
            Batch size for data loaders
        debug : bool
            Whether to use debug mode
        """
        try:
            from flamby.datasets.fed_tcga_brca import (
                FedTcgaBrca,
                BaselineLoss,
                metric,
                NUM_CLIENTS,
            )
            
            self.batch_size = batch_size
            self.debug = debug
            self.num_clients = NUM_CLIENTS
            self.loss_fn = BaselineLoss()
            self.metric_fn = metric
            self.FedTcgaBrca = FedTcgaBrca
            self.available = True
        except ImportError:
            self.available = False
            print("❌ TCGA-BRCA dataset not available in this FLamby installation")
    
    def get_train_loaders(self) -> List[torch.utils.data.DataLoader]:
        """Get training data loaders for all clients."""
        if not self.available:
            raise RuntimeError("TCGA-BRCA dataset not available")
        
        return [
            torch.utils.data.DataLoader(
                self.FedTcgaBrca(center=i, train=True, pooled=False, debug=self.debug),
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=0
            )
            for i in range(self.num_clients)
        ]
    
    def get_test_loaders(self) -> List[torch.utils.data.DataLoader]:
        """Get test data loaders for all clients."""
        if not self.available:
            raise RuntimeError("TCGA-BRCA dataset not available")
        
        return [
            torch.utils.data.DataLoader(
                self.FedTcgaBrca(center=i, train=False, pooled=False, debug=self.debug),
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0
            )
            for i in range(self.num_clients)
        ]
    
    def get_pooled_test_loader(self) -> torch.utils.data.DataLoader:
        """Get pooled test data loader."""
        if not self.available:
            raise RuntimeError("TCGA-BRCA dataset not available")
        
        return torch.utils.data.DataLoader(
            self.FedTcgaBrca(train=False, pooled=True, debug=self.debug),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0
        )
    
    def get_metric_fn(self):
        """Get evaluation metric function."""
        return self.metric_fn
    
    def get_loss_fn(self):
        """Get loss function."""
        return self.loss_fn


class IXIDataset(PersonalizedDatasetWrapper):
    """
    Wrapper for IXI brain MRI dataset.
    """
    
    def __init__(self, batch_size: int = 4, debug: bool = False):
        """
        Initialize IXI dataset wrapper.
        
        Parameters:
        -----------
        batch_size : int
            Batch size for data loaders
        debug : bool
            Whether to use debug mode
        """
        try:
            from flamby.datasets.fed_ixi import (
                FedIXI,
                BaselineLoss,
                metric,
                NUM_CLIENTS,
            )
            
            self.batch_size = batch_size
            self.debug = debug
            self.num_clients = NUM_CLIENTS
            self.loss_fn = BaselineLoss()
            self.metric_fn = metric
            self.FedIXI = FedIXI
            self.available = True
        except ImportError:
            self.available = False
            print("❌ IXI dataset not available in this FLamby installation")
    
    def get_train_loaders(self) -> List[torch.utils.data.DataLoader]:
        """Get training data loaders for all clients."""
        if not self.available:
            raise RuntimeError("IXI dataset not available")
        
        return [
            torch.utils.data.DataLoader(
                self.FedIXI(center=i, train=True, pooled=False, debug=self.debug),
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=0
            )
            for i in range(self.num_clients)
        ]
    
    def get_test_loaders(self) -> List[torch.utils.data.DataLoader]:
        """Get test data loaders for all clients."""
        if not self.available:
            raise RuntimeError("IXI dataset not available")
        
        return [
            torch.utils.data.DataLoader(
                self.FedIXI(center=i, train=False, pooled=False, debug=self.debug),
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0
            )
            for i in range(self.num_clients)
        ]
    
    def get_pooled_test_loader(self) -> torch.utils.data.DataLoader:
        """Get pooled test data loader."""
        if not self.available:
            raise RuntimeError("IXI dataset not available")
        
        return torch.utils.data.DataLoader(
            self.FedIXI(train=False, pooled=True, debug=self.debug),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0
        )
    
    def get_metric_fn(self):
        """Get evaluation metric function."""
        return self.metric_fn
    
    def get_loss_fn(self):
        """Get loss function."""
        return self.loss_fn


def get_dataset_wrapper(
    dataset_name: str,
    batch_size: int = 32,
    debug: bool = False
) -> PersonalizedDatasetWrapper:
    """
    Get a dataset wrapper by name.
    
    Parameters:
    -----------
    dataset_name : str
        Name of dataset ("heart_disease", "tcga_brca", "ixi")
    batch_size : int
        Batch size for data loaders
    debug : bool
        Whether to use debug mode
        
    Returns:
    --------
    PersonalizedDatasetWrapper
        Dataset wrapper instance
    """
    dataset_name = dataset_name.lower().replace("-", "_")
    
    if dataset_name == "heart_disease":
        return HeartDiseaseDataset(batch_size=batch_size, debug=debug)
    elif dataset_name == "tcga_brca":
        return TcgaBrcaDataset(batch_size=batch_size, debug=debug)
    elif dataset_name == "ixi":
        return IXIDataset(batch_size=batch_size, debug=debug)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# Import configurations
from . import configs as configs_module
DATASET_CONFIGS = configs_module.DATASET_CONFIGS
get_dataset_config = configs_module.get_dataset_config
get_all_dataset_configs = configs_module.get_all_dataset_configs
print_dataset_configs = configs_module.print_dataset_configs


# Public API
__all__ = [
    "PersonalizedDatasetWrapper",
    "HeartDiseaseDataset",
    "TcgaBrcaDataset", 
    "IXIDataset",
    "get_dataset_wrapper",
    "DATASET_CONFIGS",
    "get_dataset_config",
    "get_all_dataset_configs",
    "print_dataset_configs",
]
