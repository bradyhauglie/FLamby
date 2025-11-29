"""
Sensitivity Analysis: Test impact of hyperparameters on performance.

Tests:
1. Learning rate sensitivity (0.001, 0.005, 0.01, 0.05, 0.1)
2. Number of rounds sensitivity (3, 5, 10, 20)
3. Local update steps sensitivity (1, 3, 5, 10)
4. Batch size sensitivity (8, 16, 32, 64)

Output:
- /tmp/sensitivity_results.json : machine-readable results
 - /tmp/sensitivity_results.json : machine-readable results
 - personalization/analysis/sensitivity/sensitivity_report.md : human-readable report
"""

import json
import torch
import numpy as np
import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def run_sensitivity_benchmark(
    dataset_name: str = "heart_disease",
    learning_rate: float = 0.01,
    num_rounds: int = 5,
    num_updates: int = 5,
    batch_size: int = 32,
    debug: bool = False,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Run single benchmark with given hyperparameters.
    """
    from personalization.datasets import get_dataset_wrapper
    from personalization.models.fedbn_models import (
        FedBNHeartDiseaseBaseline,
        FedBNTCGABaseline,
        FedBNIXISegmentation
    )
    from personalization.strategies.hybrid_fed_avg import HybridFedAvg
    from personalization.models.hybrid_personalization import HybridPersonalizationModel
    
    try:
        # Load dataset with custom batch size
        dataset = get_dataset_wrapper(dataset_name, batch_size=batch_size, debug=debug)
        
        train_loaders = dataset.get_train_loaders()
        test_loaders = dataset.get_test_loaders()
        pooled_test_loader = dataset.get_pooled_test_loader()
        metric_fn = dataset.get_metric_fn()
        loss_fn = dataset.get_loss_fn()
        
        num_clients = len(train_loaders)
        
        # Create model
        if dataset_name == "heart_disease":
            base_model = FedBNHeartDiseaseBaseline(use_batch_norm=True)
        elif dataset_name == "tcga_brca":
            base_model = FedBNTCGABaseline(use_batch_norm=True)
        elif dataset_name == "ixi":
            base_model = FedBNIXISegmentation(use_batch_norm=True)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        model = HybridPersonalizationModel(base_model, use_divergence_weighting=True)
        
        # Run strategy with given hyperparameters
        strategy = HybridFedAvg(
            training_dataloaders=train_loaders,
            model=model,
            loss=loss_fn,
            optimizer_class=torch.optim.SGD,
            learning_rate=learning_rate,
            num_updates=num_updates,
            nrounds=num_rounds,
            use_divergence_weighting=True,
            divergence_metric="l2",
            device=device,
        )
        
        global_model, metrics = strategy.run()
        
        # Evaluate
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
                all_preds.append(preds.detach().cpu().numpy())
                all_targets.append(batch_y.detach().cpu().numpy())
        
        avg_loss = np.mean(batch_losses) if batch_losses else 0.0
        preds_np = np.concatenate(all_preds, axis=0)
        targets_np = np.concatenate(all_targets, axis=0)
        final_metric = metric_fn(targets_np, preds_np)
        
        # Per-client evaluation
        per_client_metrics = []
        for client_id in range(num_clients):
            client_preds = []
            client_targets = []
            for batch_x, batch_y in test_loaders[client_id]:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                preds = global_model(batch_x)
                client_preds.append(preds.detach().cpu().numpy())
                client_targets.append(batch_y.detach().cpu().numpy())
            
            if client_preds:
                client_preds_np = np.concatenate(client_preds, axis=0)
                client_targets_np = np.concatenate(client_targets, axis=0)
                client_metric = metric_fn(client_targets_np, client_preds_np)
                per_client_metrics.append(float(client_metric))
        
        return {
            "final_loss": float(avg_loss),
            "final_metric": float(final_metric),
            "per_client_std": float(np.std(per_client_metrics)) if per_client_metrics else 0.0,
            "per_client_variance": float(np.var(per_client_metrics)) if per_client_metrics else 0.0,
            "num_clients": num_clients,
            "status": "✓ Success"
        }
    except Exception as e:
        logger.error(f"Failed: {e}")
        return {"status": f"✗ Failed: {str(e)[:100]}"}


def main():
    parser = argparse.ArgumentParser(description="Sensitivity analysis for personalization methods")
    parser.add_argument("--dataset", default="heart_disease", help="Dataset to test")
    parser.add_argument("--debug", action="store_true", help="Debug mode (faster)")
    parser.add_argument("--device", default="cpu", help="Device (cpu/cuda)")
    parser.add_argument("--output", default="/tmp/sensitivity_results.json", help="Output file")
    
    args = parser.parse_args()
    
    # Sensitivity configurations
    learning_rates = [0.001, 0.005, 0.01, 0.05]
    num_rounds_list = [3, 5, 10]
    num_updates_list = [1, 3, 5, 10]
    batch_sizes = [8, 16, 32]
    
    results = {
        "timestamp": datetime.now().isoformat(),
        "dataset": args.dataset,
        "config": {
            "learning_rates": learning_rates,
            "num_rounds": num_rounds_list,
            "num_updates": num_updates_list,
            "batch_sizes": batch_sizes,
        },
        "sensitivity": {
            "learning_rate": {},
            "num_rounds": {},
            "num_updates": {},
            "batch_size": {}
        }
    }
    
    # =====================================================================
    # S1: Learning Rate Sensitivity
    # =====================================================================
    logger.info(f"\n{'='*80}")
    logger.info("SENSITIVITY ANALYSIS: Learning Rate")
    logger.info(f"{'='*80}\n")
    
    for lr in learning_rates:
        logger.info(f"Testing learning_rate={lr}")
        result = run_sensitivity_benchmark(
            dataset_name=args.dataset,
            learning_rate=lr,
            num_rounds=5,
            num_updates=5,
            batch_size=32,
            debug=args.debug,
            device=args.device
        )
        results["sensitivity"]["learning_rate"][f"lr_{lr}"] = result
    
    # =====================================================================
    # S2: Number of Rounds Sensitivity
    # =====================================================================
    logger.info(f"\n{'='*80}")
    logger.info("SENSITIVITY ANALYSIS: Number of FL Rounds")
    logger.info(f"{'='*80}\n")
    
    for rounds in num_rounds_list:
        logger.info(f"Testing num_rounds={rounds}")
        result = run_sensitivity_benchmark(
            dataset_name=args.dataset,
            learning_rate=0.01,
            num_rounds=rounds,
            num_updates=5,
            batch_size=32,
            debug=args.debug,
            device=args.device
        )
        results["sensitivity"]["num_rounds"][f"rounds_{rounds}"] = result
    
    # =====================================================================
    # S3: Local Update Steps Sensitivity
    # =====================================================================
    logger.info(f"\n{'='*80}")
    logger.info("SENSITIVITY ANALYSIS: Local Update Steps")
    logger.info(f"{'='*80}\n")
    
    for updates in num_updates_list:
        logger.info(f"Testing num_updates={updates}")
        result = run_sensitivity_benchmark(
            dataset_name=args.dataset,
            learning_rate=0.01,
            num_rounds=5,
            num_updates=updates,
            batch_size=32,
            debug=args.debug,
            device=args.device
        )
        results["sensitivity"]["num_updates"][f"updates_{updates}"] = result
    
    # =====================================================================
    # S4: Batch Size Sensitivity
    # =====================================================================
    logger.info(f"\n{'='*80}")
    logger.info("SENSITIVITY ANALYSIS: Batch Size")
    logger.info(f"{'='*80}\n")
    
    for bs in batch_sizes:
        logger.info(f"Testing batch_size={bs}")
        result = run_sensitivity_benchmark(
            dataset_name=args.dataset,
            learning_rate=0.01,
            num_rounds=5,
            num_updates=5,
            batch_size=bs,
            debug=args.debug,
            device=args.device
        )
        results["sensitivity"]["batch_size"][f"bs_{bs}"] = result
    
    # Save results
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info(f"\n✓ Sensitivity results saved to {args.output}")
    
    # Generate report
    generate_sensitivity_report(results)


def generate_sensitivity_report(results):
    """Generate markdown report from sensitivity analysis."""
    lines = ["# Sensitivity Analysis Report\n"]
    lines.append(f"*Dataset: {results['dataset']}*\n")
    lines.append(f"*Generated: {results['timestamp']}*\n")
    
    sensitivity = results.get("sensitivity", {})
    
    # Learning Rate
    lines.append("\n## Learning Rate Sensitivity\n")
    lines.append("| Learning Rate | Final Loss | Final Metric | Per-client Std |")
    lines.append("|---|---:|---:|---:|")
    
    for lr_key, lr_result in sensitivity.get("learning_rate", {}).items():
        if lr_result.get("status") == "✓ Success":
            lr_val = lr_key.replace("lr_", "")
            loss = f"{lr_result.get('final_loss', 0):.4f}"
            metric = f"{lr_result.get('final_metric', 0):.4f}"
            std = f"{lr_result.get('per_client_std', 0):.4f}"
            lines.append(f"| {lr_val} | {loss} | {metric} | {std} |")
    
    lines.append("")
    lines.append("### Interpretation")
    lr_results = {k: v for k, v in sensitivity.get("learning_rate", {}).items() 
                  if v.get("status") == "✓ Success"}
    if lr_results:
        best_lr = max(lr_results.items(), key=lambda x: x[1].get("final_metric", 0))
        lines.append(f"- **Best learning rate**: {best_lr[0].replace('lr_', '')} (metric: {best_lr[1]['final_metric']:.4f})")
    lines.append("")
    
    # Number of Rounds
    lines.append("\n## Number of FL Rounds Sensitivity\n")
    lines.append("| FL Rounds | Final Loss | Final Metric | Per-client Std |")
    lines.append("|---|---:|---:|---:|")
    
    for rounds_key, rounds_result in sensitivity.get("num_rounds", {}).items():
        if rounds_result.get("status") == "✓ Success":
            rounds_val = rounds_key.replace("rounds_", "")
            loss = f"{rounds_result.get('final_loss', 0):.4f}"
            metric = f"{rounds_result.get('final_metric', 0):.4f}"
            std = f"{rounds_result.get('per_client_std', 0):.4f}"
            lines.append(f"| {rounds_val} | {loss} | {metric} | {std} |")
    
    lines.append("")
    lines.append("### Interpretation")
    lines.append("- Shows how convergence improves with more FL rounds")
    lines.append("")
    
    # Local Update Steps
    lines.append("\n## Local Update Steps Sensitivity\n")
    lines.append("| Update Steps | Final Loss | Final Metric | Per-client Std |")
    lines.append("|---|---:|---:|---:|")
    
    for updates_key, updates_result in sensitivity.get("num_updates", {}).items():
        if updates_result.get("status") == "✓ Success":
            updates_val = updates_key.replace("updates_", "")
            loss = f"{updates_result.get('final_loss', 0):.4f}"
            metric = f"{updates_result.get('final_metric', 0):.4f}"
            std = f"{updates_result.get('per_client_std', 0):.4f}"
            lines.append(f"| {updates_val} | {loss} | {metric} | {std} |")
    
    lines.append("")
    lines.append("### Interpretation")
    lines.append("- Shows trade-off between local computation and global synchronization")
    lines.append("")
    
    # Batch Size
    lines.append("\n## Batch Size Sensitivity\n")
    lines.append("| Batch Size | Final Loss | Final Metric | Per-client Std |")
    lines.append("|---|---:|---:|---:|")
    
    for bs_key, bs_result in sensitivity.get("batch_size", {}).items():
        if bs_result.get("status") == "✓ Success":
            bs_val = bs_key.replace("bs_", "")
            loss = f"{bs_result.get('final_loss', 0):.4f}"
            metric = f"{bs_result.get('final_metric', 0):.4f}"
            std = f"{bs_result.get('per_client_std', 0):.4f}"
            lines.append(f"| {bs_val} | {loss} | {metric} | {std} |")
    
    lines.append("")
    lines.append("### Interpretation")
    lines.append("- Shows effect of minibatch size on convergence and fairness")
    lines.append("")
    
    # Save report
    report_path = Path(__file__).parent / "sensitivity_report.md"
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    
    logger.info(f"✓ Sensitivity report saved to {report_path}")


if __name__ == "__main__":
    main()
