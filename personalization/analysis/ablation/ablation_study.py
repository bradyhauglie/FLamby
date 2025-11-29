"""
Ablation Study: Test impact of individual components on performance.

Tests:
1. Batch Normalization effect (FedBN with/without batch norm)
2. Divergence Weighting effect (Hybrid with/without divergence weighting)
3. Divergence Metric comparison (L2, cosine, KL divergence)
4. Personalization effect (local params vs global only)

Output:
- /tmp/ablation_results.json : machine-readable results
 - /tmp/ablation_results.json : machine-readable results
 - personalization/analysis/ablation/ablation_report.md : human-readable report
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


def run_ablation_benchmark(
    dataset_name: str = "heart_disease",
    num_rounds: int = 5,
    num_clients: int = None,
    debug: bool = False,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Run ablation study on a single dataset.
    
    Tests:
    - FedAvg (no personalization)
    - FedBN without batch norm
    - FedBN with batch norm
    - Hybrid without divergence weighting
    - Hybrid with L2 divergence weighting
    - Hybrid with cosine divergence weighting
    """
    from personalization.datasets import get_dataset_wrapper
    from personalization.models.fedbn_models import (
        FedBNHeartDiseaseBaseline,
        FedBNTCGABaseline,
        FedBNIXISegmentation
    )
    from personalization.strategies.hybrid_fed_avg import HybridFedAvg
    from personalization.models.hybrid_personalization import HybridPersonalizationModel
    
    logger.info(f"\n{'='*80}")
    logger.info(f"ABLATION STUDY: {dataset_name.upper()}")
    logger.info(f"{'='*80}\n")
    
    # Load dataset
    batch_size = 4 if dataset_name == "ixi" else 32
    dataset = get_dataset_wrapper(dataset_name, batch_size=batch_size, debug=debug)
    
    train_loaders = dataset.get_train_loaders()
    test_loaders = dataset.get_test_loaders()
    pooled_test_loader = dataset.get_pooled_test_loader()
    metric_fn = dataset.get_metric_fn()
    loss_fn = dataset.get_loss_fn()
    
    if num_clients is not None:
        train_loaders = train_loaders[:num_clients]
        test_loaders = test_loaders[:num_clients]
        num_clients_actual = num_clients
    else:
        num_clients_actual = len(train_loaders)
    
    logger.info(f"Dataset: {num_clients_actual} clients, {len(train_loaders[0].dataset)} samples/client")
    
    results = {
        "dataset": dataset_name,
        "num_rounds": num_rounds,
        "num_clients": num_clients_actual,
        "timestamp": datetime.now().isoformat(),
        "ablations": {}
    }
    
    # Helper function to create base model
    def create_base_model(use_batch_norm: bool = True):
        if dataset_name == "heart_disease":
            model = FedBNHeartDiseaseBaseline(use_batch_norm=use_batch_norm)
        elif dataset_name == "tcga_brca":
            model = FedBNTCGABaseline(use_batch_norm=use_batch_norm)
        elif dataset_name == "ixi":
            model = FedBNIXISegmentation(use_batch_norm=use_batch_norm)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        return model
    
    # Helper function to evaluate strategy
    def evaluate_strategy(strategy_name: str, strategy):
        logger.info(f"\n  Testing: {strategy_name}...")
        try:
            global_model, metrics = strategy.run()
            
            # Evaluate on pooled test set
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
            for client_id in range(num_clients_actual):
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
                "per_client_metrics": per_client_metrics,
                "per_client_std": float(np.std(per_client_metrics)) if per_client_metrics else 0.0,
                "per_client_variance": float(np.var(per_client_metrics)) if per_client_metrics else 0.0,
                "status": "✓ Success"
            }
        except Exception as e:
            logger.error(f"    ✗ Failed: {e}")
            return {"status": f"✗ Failed: {e}"}
    
    # =====================================================================
    # A1: Batch Normalization Effect
    # =====================================================================
    logger.info("\n🔹 Ablation 1: Batch Normalization Effect")
    
    # FedBN without batch norm
    model = create_base_model(use_batch_norm=False)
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
    results["ablations"]["fedbn_no_bn"] = evaluate_strategy("FedAvg (no batch norm)", strategy)
    
    # FedBN with batch norm
    model = create_base_model(use_batch_norm=True)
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
    results["ablations"]["fedbn_with_bn"] = evaluate_strategy("FedBN (with batch norm)", strategy)
    
    # =====================================================================
    # A2: Divergence Weighting Effect
    # =====================================================================
    logger.info("\n🔹 Ablation 2: Divergence Weighting Effect")
    
    # Hybrid without divergence weighting
    model = create_base_model(use_batch_norm=True)
    model = HybridPersonalizationModel(model, use_divergence_weighting=False)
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
    results["ablations"]["hybrid_no_weighting"] = evaluate_strategy("Hybrid (no divergence weighting)", strategy)
    
    # Hybrid with divergence weighting
    model = create_base_model(use_batch_norm=True)
    model = HybridPersonalizationModel(model, use_divergence_weighting=True)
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
    results["ablations"]["hybrid_with_weighting"] = evaluate_strategy("Hybrid (with L2 weighting)", strategy)
    
    # =====================================================================
    # A3: Divergence Metric Comparison
    # =====================================================================
    logger.info("\n🔹 Ablation 3: Divergence Metric Comparison")
    
    for metric in ["l2", "cosine"]:
        model = create_base_model(use_batch_norm=True)
        model = HybridPersonalizationModel(model, use_divergence_weighting=True)
        strategy = HybridFedAvg(
            training_dataloaders=train_loaders,
            model=model,
            loss=loss_fn,
            optimizer_class=torch.optim.SGD,
            learning_rate=0.01,
            num_updates=5,
            nrounds=num_rounds,
            use_divergence_weighting=True,
            divergence_metric=metric,
            device=device,
        )
        results["ablations"][f"hybrid_divergence_{metric}"] = evaluate_strategy(
            f"Hybrid (divergence: {metric.upper()})", strategy
        )
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Ablation study for personalization methods")
    parser.add_argument("--datasets", nargs="+", default=["heart_disease"], 
                       help="Datasets to test")
    parser.add_argument("--num_rounds", type=int, default=5, help="FL rounds")
    parser.add_argument("--debug", action="store_true", help="Debug mode")
    parser.add_argument("--device", default="cpu", help="Device (cpu/cuda)")
    parser.add_argument("--output", default="/tmp/ablation_results.json", help="Output file")
    
    args = parser.parse_args()
    
    all_results = {
        "timestamp": datetime.now().isoformat(),
        "config": vars(args),
        "datasets": {}
    }
    
    for dataset in args.datasets:
        logger.info(f"\n{'#'*80}")
        logger.info(f"# ABLATION: {dataset.upper()}")
        logger.info(f"{'#'*80}")
        
        try:
            result = run_ablation_benchmark(
                dataset_name=dataset,
                num_rounds=args.num_rounds,
                debug=args.debug,
                device=args.device
            )
            all_results["datasets"][dataset] = result
        except Exception as e:
            logger.error(f"Failed to run ablation on {dataset}: {e}")
            all_results["datasets"][dataset] = {"status": f"Failed: {e}"}
    
    # Save results
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    
    logger.info(f"\n✓ Ablation results saved to {args.output}")
    
    # Generate markdown report
    generate_ablation_report(all_results)


def generate_ablation_report(results):
    """Generate markdown report from ablation results."""
    lines = ["# Ablation Study Report\n"]
    lines.append(f"*Generated: {results['timestamp']}*\n")
    
    for dataset, dataset_results in results.get("datasets", {}).items():
        lines.append(f"## Dataset: {dataset.upper()}\n")
        
        if "ablations" not in dataset_results:
            lines.append("No results available.\n")
            continue
        
        ablations = dataset_results["ablations"]
        
        # Create comparison table
        lines.append("| Component | Final Loss | Final Metric | Per-client Std | Status |")
        lines.append("|-----------|-----------|----------|------|--------|")
        
        for ablation_name, ablation_result in ablations.items():
            loss = ablation_result.get("final_loss", "N/A")
            metric = ablation_result.get("final_metric", "N/A")
            std = ablation_result.get("per_client_std", "N/A")
            status = ablation_result.get("status", "Unknown")
            
            # Format values
            if isinstance(loss, (int, float)):
                loss = f"{loss:.4f}"
            if isinstance(metric, (int, float)):
                metric = f"{metric:.4f}"
            if isinstance(std, (int, float)):
                std = f"{std:.4f}"
            
            lines.append(f"| {ablation_name} | {loss} | {metric} | {std} | {status} |")
        
        lines.append("")
        
        # Analysis
        lines.append("### Key Findings\n")
        successful = {k: v for k, v in ablations.items() if v.get("status") == "✓ Success"}
        
        if successful:
            # Best performing ablation
            best_ablation = max(successful.items(), 
                              key=lambda x: x[1].get("final_metric", 0))
            lines.append(f"- **Best performer**: {best_ablation[0]} (metric: {best_ablation[1]['final_metric']:.4f})")
            
            # Batch norm effect
            bn_with = successful.get("fedbn_with_bn", {}).get("final_metric")
            bn_without = successful.get("fedbn_no_bn", {}).get("final_metric")
            if bn_with is not None and bn_without is not None:
                diff = bn_with - bn_without
                lines.append(f"- **Batch Norm effect**: {diff:+.4f} (with BN: {bn_with:.4f}, without: {bn_without:.4f})")
            
            # Divergence weighting effect
            div_with = successful.get("hybrid_with_weighting", {}).get("final_metric")
            div_without = successful.get("hybrid_no_weighting", {}).get("final_metric")
            if div_with is not None and div_without is not None:
                diff = div_with - div_without
                lines.append(f"- **Divergence weighting effect**: {diff:+.4f} (with weighting: {div_with:.4f}, without: {div_without:.4f})")
        
        lines.append("")
    
    # Save report
    report_path = Path(__file__).parent / "ablation_report.md"
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    
    logger.info(f"✓ Ablation report saved to {report_path}")


if __name__ == "__main__":
    main()
