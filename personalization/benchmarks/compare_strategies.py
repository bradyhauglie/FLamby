"""
Strategy Comparison Benchmark

Compares different personalization strategies on various datasets.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Callable, Any
import numpy as np


def compare_strategies_on_dataset(
    strategies_dict: Dict[str, Any],
    dataset_loader: torch.utils.data.DataLoader,
    test_loaders: List[torch.utils.data.DataLoader],
    metric_fn: Callable,
    num_rounds: int = 10,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Compare multiple personalization strategies on a dataset.
    
    Parameters:
    -----------
    strategies_dict : Dict[str, Any]
        Dictionary of strategy_name -> strategy_config pairs
    dataset_loader : torch.utils.data.DataLoader
        Training data loader
    test_loaders : List[torch.utils.data.DataLoader]
        List of test data loaders (one per client)
    metric_fn : Callable
        Evaluation metric function
    num_rounds : int
        Number of federated rounds
    device : str
        Device to use ("cpu" or "cuda")
        
    Returns:
    --------
    Dict[str, Any]
        Comparison results with metrics for each strategy
    """
    results = {}
    
    for strategy_name, strategy_config in strategies_dict.items():
        print(f"\nBenchmarking: {strategy_name}")
        
        # Extract configuration
        model = strategy_config.get('model')
        loss_fn = strategy_config.get('loss')
        strategy_class = strategy_config.get('strategy_class')
        strategy_kwargs = strategy_config.get('kwargs', {})
        
        if not all([model, loss_fn, strategy_class]):
            print(f"  ❌ Incomplete configuration for {strategy_name}")
            continue
        
        try:
            # Initialize strategy
            strategy = strategy_class(
                training_dataloaders=[dataset_loader],
                model=model,
                loss=loss_fn,
                nrounds=num_rounds,
                device=device,
                **strategy_kwargs
            )
            
            # Run training
            final_model, metrics = strategy.run()
            
            # Evaluate
            final_model.eval()
            test_metrics = []
            for test_loader in test_loaders:
                client_metrics = []
                for X, y in test_loader:
                    X, y = X.to(device), y.to(device)
                    with torch.no_grad():
                        preds = final_model(X)
                    client_metrics.append(metric_fn(preds, y))
                test_metrics.append(np.mean(client_metrics))
            
            results[strategy_name] = {
                'final_loss': metrics.get('round_losses', [0])[-1],
                'mean_test_metric': np.mean(test_metrics),
                'std_test_metric': np.std(test_metrics),
                'per_client_metrics': test_metrics,
                'training_metrics': metrics
            }
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            results[strategy_name] = {'error': str(e)}
    
    return results


def benchmark_divergence_metrics(
    model: nn.Module,
    dataset_loaders: List[torch.utils.data.DataLoader],
    divergence_metrics: List[str],
    num_rounds: int = 5,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Benchmark different divergence metrics.
    
    Parameters:
    -----------
    model : nn.Module
        Model to use
    dataset_loaders : List[torch.utils.data.DataLoader]
        List of data loaders
    divergence_metrics : List[str]
        List of divergence metrics to test
    num_rounds : int
        Number of rounds
    device : str
        Device to use
        
    Returns:
    --------
    Dict[str, Any]
        Results for each divergence metric
    """
    from personalization.strategies import HybridFedAvg
    
    results = {}
    
    for metric in divergence_metrics:
        print(f"\nTesting divergence metric: {metric}")
        
        try:
            strategy = HybridFedAvg(
                training_dataloaders=dataset_loaders,
                model=model,
                loss=nn.BCEWithLogitsLoss(),
                optimizer_class=torch.optim.SGD,
                learning_rate=0.01,
                num_updates=50,
                nrounds=num_rounds,
                use_divergence_weighting=True,
                divergence_metric=metric,
                device=device
            )
            
            final_model, metrics = strategy.run()
            
            results[metric] = {
                'final_loss': metrics['round_losses'][-1],
                'loss_history': metrics['round_losses'],
                'divergences': metrics.get('divergences_per_round', [])
            }
            
        except Exception as e:
            print(f"  ❌ Error with {metric}: {e}")
            results[metric] = {'error': str(e)}
    
    return results


def benchmark_hyperparameters(
    model: nn.Module,
    dataset_loaders: List[torch.utils.data.DataLoader],
    hyperparams: Dict[str, List[Any]],
    num_rounds: int = 5,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Benchmark different hyperparameter configurations.
    
    Parameters:
    -----------
    model : nn.Module
        Model to use
    dataset_loaders : List[torch.utils.data.DataLoader]
        List of data loaders
    hyperparams : Dict[str, List[Any]]
        Dictionary of hyperparameter_name -> list of values
    num_rounds : int
        Number of rounds
    device : str
        Device to use
        
    Returns:
    --------
    Dict[str, Any]
        Results for each hyperparameter combination
    """
    from personalization.strategies import HybridFedAvg
    import itertools
    
    results = {}
    
    # Generate all combinations
    param_names = list(hyperparams.keys())
    param_values = list(hyperparams.values())
    combinations = itertools.product(*param_values)
    
    for i, combo in enumerate(combinations):
        params = dict(zip(param_names, combo))
        config_name = f"Config_{i}_" + "_".join(f"{k}={v}" for k, v in params.items())
        
        print(f"\nTesting: {config_name}")
        
        try:
            strategy = HybridFedAvg(
                training_dataloaders=dataset_loaders,
                model=model,
                loss=nn.BCEWithLogitsLoss(),
                optimizer_class=torch.optim.SGD,
                nrounds=num_rounds,
                device=device,
                **params
            )
            
            final_model, metrics = strategy.run()
            
            results[config_name] = {
                'hyperparams': params,
                'final_loss': metrics['round_losses'][-1],
                'loss_history': metrics['round_losses'],
            }
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            results[config_name] = {'error': str(e)}
    
    return results
