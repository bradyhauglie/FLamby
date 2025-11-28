"""
Comprehensive benchmark runner for all datasets and strategies.

Runs personalization benchmarks on all available datasets, comparing
FedBN, Hybrid Personalization, and baseline strategies.

Usage:
    python benchmark_all_datasets.py --datasets heart_disease tcga_brca --num_rounds 10
    python benchmark_all_datasets.py --datasets ixi --debug
"""

import json
import torch
import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def run_dataset_benchmark(
    dataset_name: str,
    num_rounds: int = 5,
    num_clients: int = None,
    debug: bool = False,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Run benchmark on a single dataset.
    
    Parameters:
    -----------
    dataset_name : str
        Dataset name ("heart_disease", "tcga_brca", "ixi")
    num_rounds : int
        Number of FL rounds
    num_clients : int
        Number of clients (None = use all)
    debug : bool
        Debug mode (faster, smaller dataset)
    device : str
        Device to use ("cpu", "cuda")
        
    Returns:
    --------
    Dict[str, Any]
        Benchmark results with metrics per strategy
    """
    from personalization.datasets import get_dataset_wrapper
    from personalization.models.fedbn_models import (
        FedBNHeartDiseaseBaseline,
        FedBNTCGABaseline,
        FedBNIXISegmentation
    )
    from personalization.strategies.hybrid_fed_avg import HybridFedAvg
    from personalization.models.hybrid_personalization import HybridPersonalizationModel
    from flamby.strategies import FedAvg
    
    logger.info(f"\n{'='*80}")
    logger.info(f"Running benchmark on {dataset_name.upper()}")
    logger.info(f"{'='*80}\n")
    
    # Get dataset wrapper
    batch_size = 4 if dataset_name == "ixi" else 32
    dataset = get_dataset_wrapper(dataset_name, batch_size=batch_size, debug=debug)
    
    train_loaders = dataset.get_train_loaders()
    test_loaders = dataset.get_test_loaders()
    pooled_test_loader = dataset.get_pooled_test_loader()
    metric_fn = dataset.get_metric_fn()
    loss_fn = dataset.get_loss_fn()
    
    # Limit clients if specified
    if num_clients is not None:
        train_loaders = train_loaders[:num_clients]
        test_loaders = test_loaders[:num_clients]
        num_clients_actual = num_clients
    else:
        num_clients_actual = len(train_loaders)
    
    logger.info(f"Dataset loaded: {num_clients_actual} clients")
    logger.info(f"Training samples per client: {len(train_loaders[0].dataset)}")
    
    results = {
        "dataset": dataset_name,
        "num_rounds": num_rounds,
        "num_clients": num_clients_actual,
        "debug": debug,
        "timestamp": datetime.now().isoformat(),
        "strategies": {}
    }
    
    # ========================================================================
    # Strategy 1: FedBN Baseline
    # ========================================================================
    logger.info("\n🔷 Running FedBN Baseline...")
    
    try:
        # Create models
        if dataset_name == "heart_disease":
            model = FedBNHeartDiseaseBaseline(use_batch_norm=True)
        elif dataset_name == "tcga_brca":
            model = FedBNTCGABaseline(use_batch_norm=True)
        elif dataset_name == "ixi":
            model = FedBNIXISegmentation(use_batch_norm=True)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        # Initialize FedBN strategy
        strategy = HybridFedAvg(
            model=model,
            loss_fn=loss_fn,
            device=device,
            server_step_size=1.0,
            num_updates=5,
            use_divergence_weighting=False,  # No divergence weighting for FedBN
        )
        
        # Train
        loss_history = []
        final_metrics = {}
        
        for round_idx in range(num_rounds):
            logger.info(f"  Round {round_idx + 1}/{num_rounds}")
            
            # Local training on each client
            for client_id in range(num_clients_actual):
                strategy.client_id = client_id
                strategy.local_train(train_loaders[client_id])
            
            # Aggregate models
            strategy.aggregate_models(num_clients_actual)
            
            # Evaluation
            model.eval()
            with torch.no_grad():
                all_preds = []
                all_targets = []
                batch_losses = []
                
                for batch_x, batch_y in pooled_test_loader:
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                    
                    preds = model(batch_x)
                    loss = loss_fn(preds, batch_y)
                    
                    batch_losses.append(loss.item())
                    all_preds.append(preds.cpu())
                    all_targets.append(batch_y.cpu())
                
                avg_loss = sum(batch_losses) / len(batch_losses)
                loss_history.append(avg_loss)
                logger.info(f"    Loss: {avg_loss:.4f}")
        
        # Compute final metrics
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        final_metrics = metric_fn(all_preds, all_targets)
        
        results["strategies"]["fedbn"] = {
            "loss_history": loss_history,
            "final_loss": loss_history[-1],
            "mean_loss": sum(loss_history) / len(loss_history),
            "metrics": final_metrics,
            "status": "✓ Success"
        }
        
        logger.info(f"  ✓ FedBN completed - Final loss: {loss_history[-1]:.4f}")
        
    except Exception as e:
        logger.error(f"  ✗ FedBN failed: {e}")
        results["strategies"]["fedbn"] = {"status": f"✗ Failed: {e}"}
    
    # ========================================================================
    # Strategy 2: Hybrid Personalization
    # ========================================================================
    logger.info("\n🔶 Running Hybrid Personalization (Divergence-Weighted)...")
    
    try:
        # Create models
        if dataset_name == "heart_disease":
            base_model = FedBNHeartDiseaseBaseline(use_batch_norm=True)
            model = HybridPersonalizationModel(base_model, divergence_metric="l2")
        elif dataset_name == "tcga_brca":
            base_model = FedBNTCGABaseline(use_batch_norm=True)
            model = HybridPersonalizationModel(base_model, divergence_metric="l2")
        elif dataset_name == "ixi":
            base_model = FedBNIXISegmentation(use_batch_norm=True)
            model = HybridPersonalizationModel(base_model, divergence_metric="l2")
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        # Initialize Hybrid strategy
        strategy = HybridFedAvg(
            model=model,
            loss_fn=loss_fn,
            device=device,
            server_step_size=1.0,
            num_updates=5,
            use_divergence_weighting=True,
        )
        
        # Train
        loss_history = []
        final_metrics = {}
        
        for round_idx in range(num_rounds):
            logger.info(f"  Round {round_idx + 1}/{num_rounds}")
            
            # Local training on each client
            for client_id in range(num_clients_actual):
                strategy.client_id = client_id
                strategy.local_train(train_loaders[client_id])
            
            # Aggregate with divergence weighting
            strategy.aggregate_models(num_clients_actual)
            
            # Evaluation
            model.eval()
            with torch.no_grad():
                all_preds = []
                all_targets = []
                batch_losses = []
                
                for batch_x, batch_y in pooled_test_loader:
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                    
                    preds = model(batch_x)
                    loss = loss_fn(preds, batch_y)
                    
                    batch_losses.append(loss.item())
                    all_preds.append(preds.cpu())
                    all_targets.append(batch_y.cpu())
                
                avg_loss = sum(batch_losses) / len(batch_losses)
                loss_history.append(avg_loss)
                logger.info(f"    Loss: {avg_loss:.4f}")
        
        # Compute final metrics
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        final_metrics = metric_fn(all_preds, all_targets)
        
        results["strategies"]["hybrid_personalization"] = {
            "loss_history": loss_history,
            "final_loss": loss_history[-1],
            "mean_loss": sum(loss_history) / len(loss_history),
            "metrics": final_metrics,
            "status": "✓ Success"
        }
        
        logger.info(f"  ✓ Hybrid completed - Final loss: {loss_history[-1]:.4f}")
        
    except Exception as e:
        logger.error(f"  ✗ Hybrid failed: {e}")
        results["strategies"]["hybrid_personalization"] = {"status": f"✗ Failed: {e}"}
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark personalization strategies on multiple datasets"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["heart_disease"],
        help="Datasets to benchmark (heart_disease, tcga_brca, ixi)"
    )
    parser.add_argument(
        "--num_rounds",
        type=int,
        default=5,
        help="Number of FL rounds per dataset"
    )
    parser.add_argument(
        "--num_clients",
        type=int,
        default=None,
        help="Number of clients per dataset (None = use all)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Use debug mode (faster, smaller dataset)"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device to use (cpu, cuda)"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON file for results"
    )
    
    args = parser.parse_args()
    
    # Run benchmarks
    all_results = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "datasets": args.datasets,
            "num_rounds": args.num_rounds,
            "num_clients": args.num_clients,
            "debug": args.debug,
            "device": args.device,
        },
        "results": {}
    }
    
    for dataset in args.datasets:
        logger.info(f"\n\n{'#'*80}")
        logger.info(f"# BENCHMARKING {dataset.upper()}")
        logger.info(f"{'#'*80}\n")
        
        try:
            result = run_dataset_benchmark(
                dataset,
                num_rounds=args.num_rounds,
                num_clients=args.num_clients,
                debug=args.debug,
                device=args.device
            )
            all_results["results"][dataset] = result
        except Exception as e:
            logger.error(f"Failed to benchmark {dataset}: {e}")
            all_results["results"][dataset] = {"status": f"Failed: {e}"}
    
    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        
        logger.info(f"\n\n✓ Results saved to {output_path}")
    
    # Print summary
    logger.info("\n\n" + "="*80)
    logger.info("BENCHMARK SUMMARY")
    logger.info("="*80 + "\n")
    
    for dataset, result in all_results["results"].items():
        logger.info(f"📊 {dataset.upper()}")
        
        if "strategies" in result:
            for strategy, metrics in result["strategies"].items():
                if "status" in metrics and "Failed" in metrics["status"]:
                    logger.info(f"  - {strategy}: {metrics['status']}")
                elif "final_loss" in metrics:
                    logger.info(f"  - {strategy}: Loss = {metrics['final_loss']:.4f}")
        else:
            logger.info(f"  Status: {result.get('status', 'Unknown')}")


if __name__ == "__main__":
    main()
