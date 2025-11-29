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
import numpy as np
import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def compute_auc_dice(predictions, targets):
    """
    Compute AUC and Dice coefficient from predictions and targets.
    
    Parameters:
    -----------
    predictions : np.ndarray
        Model predictions (probabilities for binary classification, logits or soft predictions)
    targets : np.ndarray
        Ground truth labels (0 or 1 for binary, or class indices)
        
    Returns:
    --------
    tuple : (auc, dice)
        AUC score and Dice coefficient (both None if computation fails)
    """
    try:
        from sklearn.metrics import roc_auc_score, f1_score
        
        auc = None
        dice = None
        
        # Try to compute AUC (for binary classification)
        if len(np.unique(targets)) == 2:
            try:
                # If predictions are probabilities (0-1), use directly; else convert via sigmoid
                if predictions.min() >= 0 and predictions.max() <= 1:
                    probs = predictions.squeeze()
                else:
                    probs = 1.0 / (1.0 + np.exp(-predictions.squeeze()))
                
                if probs.ndim == 1:
                    auc = roc_auc_score(targets.squeeze(), probs)
                else:
                    # Multi-class, use one-vs-rest
                    try:
                        auc = roc_auc_score(targets.squeeze(), probs, multi_class='ovr')
                    except:
                        auc = None
            except Exception as e:
                logger.debug(f"AUC computation failed: {e}")
        
        # Compute Dice coefficient (for binary or multi-class)
        try:
            # Convert predictions to binary (threshold 0.5) or class labels
            if predictions.ndim > 1 and predictions.shape[1] > 1:
                # Multi-class: argmax
                pred_labels = np.argmax(predictions, axis=1)
            else:
                # Binary: threshold at 0.5
                pred_labels = (predictions.squeeze() > 0.5).astype(int)
            
            target_labels = targets.squeeze()
            
            # Dice = 2 * TP / (2 * TP + FP + FN)
            # Equivalent to F1 score for binary classification
            dice = f1_score(target_labels, pred_labels, average='binary' if len(np.unique(target_labels)) == 2 else 'weighted', zero_division=0)
        except Exception as e:
            logger.debug(f"Dice computation failed: {e}")
        
        return auc, dice
    except ImportError:
        logger.warning("sklearn not available for AUC/Dice computation")
        return None, None
    except Exception as e:
        logger.warning(f"Error computing AUC/Dice: {e}")
        return None, None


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
        
        # Initialize FedBN strategy using the HybridFedAvg runner (no divergence weighting)
        strategy = HybridFedAvg(
            training_dataloaders=train_loaders,
            model=model,
            loss=loss_fn,
            optimizer_class=torch.optim.SGD,
            learning_rate=0.01,
            num_updates=5,
            nrounds=num_rounds,
            use_divergence_weighting=False,
            divergence_metric="l2",
            device=device,
        )

        # Run federated training (strategy.run() handles local training + aggregation)
        try:
            global_model, strategy_metrics = strategy.run()

            # Evaluate final global model on pooled test loader
            global_model.eval()
            with torch.no_grad():
                all_preds = []
                all_targets = []
                batch_losses = []
                for batch_x, batch_y in pooled_test_loader:
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                    preds = global_model(batch_x)
                    loss = loss_fn(preds, batch_y)
                    batch_losses.append(loss.item())
                    all_preds.append(preds.cpu())
                    all_targets.append(batch_y.cpu())

                avg_loss = sum(batch_losses) / max(1, len(batch_losses))

            # Convert tensors to numpy for dataset metric function
            preds_np = torch.cat(all_preds).detach().cpu().numpy()
            targets_np = torch.cat(all_targets).detach().cpu().numpy()
            final_metrics = metric_fn(targets_np, preds_np) if all_preds else {}
            
            # Compute AUC and Dice
            auc, dice = compute_auc_dice(preds_np, targets_np)

            # Evaluate per-client metrics
            per_client_metrics = {}
            per_client_auc = {}
            per_client_dice = {}
            global_model.eval()
            with torch.no_grad():
                for client_id in range(num_clients_actual):
                    client_preds = []
                    client_targets = []
                    for batch_x, batch_y in test_loaders[client_id]:
                        batch_x = batch_x.to(device)
                        batch_y = batch_y.to(device)
                        preds = global_model(batch_x)
                        client_preds.append(preds.cpu().numpy())
                        client_targets.append(batch_y.cpu().numpy())
                    
                    if client_preds:
                        client_preds_np = np.concatenate(client_preds, axis=0)
                        client_targets_np = np.concatenate(client_targets, axis=0)
                        client_metric = metric_fn(client_targets_np, client_preds_np)
                        per_client_metrics[client_id] = client_metric
                        
                        # Compute AUC and Dice per client
                        client_auc, client_dice = compute_auc_dice(client_preds_np, client_targets_np)
                        per_client_auc[client_id] = client_auc
                        per_client_dice[client_id] = client_dice

            results["strategies"]["fedbn"] = {
                "loss_history": strategy_metrics.get("round_losses", []),
                "final_loss": avg_loss,
                "mean_loss": float(strategy_metrics.get("round_losses", [avg_loss]) and float(sum(strategy_metrics.get("round_losses", [avg_loss])) / max(1, len(strategy_metrics.get("round_losses", [avg_loss]))))),
                "metrics": final_metrics,
                "auc": auc,
                "dice": dice,
                "per_client_metrics": per_client_metrics,
                "per_client_auc": per_client_auc,
                "per_client_dice": per_client_dice,
                "per_client_divergences": strategy_metrics.get("divergences", []),
                "status": "✓ Success"
            }
            logger.info(f"  ✓ FedBN completed - Final loss: {avg_loss:.4f} | Per-client metrics: {per_client_metrics}")

        except Exception as e:
            logger.error(f"  ✗ FedBN failed during run: {e}")
            results["strategies"]["fedbn"] = {"status": f"✗ Failed: {e}"}
        
    except Exception as e:
        logger.error(f"  ✗ FedBN failed: {e}")
        results["strategies"]["fedbn"] = {"status": f"✗ Failed: {e}"}
    
    # ========================================================================
    # Strategy 2: Hybrid Personalization
    # ========================================================================
    logger.info("\n🔶 Running Hybrid Personalization (Divergence-Weighted)...")

    try:
        # Create models and wrap with HybridPersonalizationModel
        if dataset_name == "heart_disease":
            base_model = FedBNHeartDiseaseBaseline(use_batch_norm=True)
        elif dataset_name == "tcga_brca":
            base_model = FedBNTCGABaseline(use_batch_norm=True)
        elif dataset_name == "ixi":
            base_model = FedBNIXISegmentation(use_batch_norm=True)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        model = HybridPersonalizationModel(base_model, use_divergence_weighting=True)

        # Initialize Hybrid strategy with divergence weighting
        strategy = HybridFedAvg(
            training_dataloaders=train_loaders,
            model=model,
            loss=loss_fn,
            optimizer_class=torch.optim.SGD,
            learning_rate=0.01,
            num_updates=5,
            nrounds=num_rounds,
            use_divergence_weighting=True,
            divergence_metric="l2",
            device=device,
        )

        # Run full federated training
        global_model, strategy_metrics = strategy.run()

        # Evaluate final global model on pooled test loader
        global_model.eval()
        with torch.no_grad():
            all_preds = []
            all_targets = []
            batch_losses = []
            for batch_x, batch_y in pooled_test_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                preds = global_model(batch_x)
                loss = loss_fn(preds, batch_y)
                batch_losses.append(loss.item())
                all_preds.append(preds.cpu())
                all_targets.append(batch_y.cpu())

            avg_loss = sum(batch_losses) / max(1, len(batch_losses))

        # Convert tensors to numpy for dataset metric function
        preds_np = torch.cat(all_preds).detach().cpu().numpy()
        targets_np = torch.cat(all_targets).detach().cpu().numpy()
        final_metrics = metric_fn(targets_np, preds_np) if all_preds else {}
        
        # Compute AUC and Dice
        auc, dice = compute_auc_dice(preds_np, targets_np)

        # Evaluate per-client metrics
        per_client_metrics = {}
        per_client_auc = {}
        per_client_dice = {}
        global_model.eval()
        with torch.no_grad():
            for client_id in range(num_clients_actual):
                client_preds = []
                client_targets = []
                for batch_x, batch_y in test_loaders[client_id]:
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                    preds = global_model(batch_x)
                    client_preds.append(preds.cpu().numpy())
                    client_targets.append(batch_y.cpu().numpy())
                
                if client_preds:
                    client_preds_np = np.concatenate(client_preds, axis=0)
                    client_targets_np = np.concatenate(client_targets, axis=0)
                    client_metric = metric_fn(client_targets_np, client_preds_np)
                    per_client_metrics[client_id] = client_metric
                    
                    # Compute AUC and Dice per client
                    client_auc, client_dice = compute_auc_dice(client_preds_np, client_targets_np)
                    per_client_auc[client_id] = client_auc
                    per_client_dice[client_id] = client_dice

        results["strategies"]["hybrid_personalization"] = {
            "loss_history": strategy_metrics.get("round_losses", []),
            "final_loss": avg_loss,
            "mean_loss": float(strategy_metrics.get("round_losses") and float(sum(strategy_metrics.get("round_losses", [avg_loss])) / max(1, len(strategy_metrics.get("round_losses", [avg_loss]))))),
            "metrics": final_metrics,
            "auc": auc,
            "dice": dice,
            "per_client_metrics": per_client_metrics,
            "per_client_auc": per_client_auc,
            "per_client_dice": per_client_dice,
            "per_client_divergences": strategy_metrics.get("divergences", []),
            "status": "✓ Success"
        }

        logger.info(f"  ✓ Hybrid completed - Final loss: {avg_loss:.4f} | Per-client metrics: {per_client_metrics}")

    except Exception as e:
        logger.error(f"  ✗ Hybrid failed during run: {e}")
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
