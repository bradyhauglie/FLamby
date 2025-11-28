"""
Benchmark Script for Personalization Methods

Demonstrates how to use the personalization framework with FLamby datasets.
Compares FedAvg baseline with FedBN and Hybrid Personalization.
"""

import torch
import torch.nn as nn
import argparse
from typing import Tuple
import numpy as np

# Set up paths
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def run_heart_disease_benchmark(debug: bool = True):
    """
    Benchmark personalization methods on Heart Disease dataset.
    """
    print("\n" + "=" * 80)
    print("HEART DISEASE DATASET - PERSONALIZATION BENCHMARK")
    print("=" * 80)
    
    # Import dataset
    from flamby.datasets.fed_heart_disease import (
        FedHeartDisease,
        BaselineLoss,
        metric,
        BATCH_SIZE,
        NUM_CLIENTS,
    )
    from flamby.utils import evaluate_model_on_tests
    
    # Import personalization models and strategies
    from personalization.models import FedBNHeartDiseaseBaseline
    from personalization.strategies import HybridFedAvg
    from personalization.utils.metrics import (
        evaluate_per_client_performance,
        compute_fairness,
        summarize_results
    )
    
    print(f"\nLoading Heart Disease dataset ({NUM_CLIENTS} clients)...")
    
    # Create data loaders
    # Use minimum batch size of 2 to avoid batch norm issues (requires at least 2 samples)
    batch_size = max(2, BATCH_SIZE // 4) if debug else BATCH_SIZE
    
    train_dataloaders = [
        torch.utils.data.DataLoader(
            FedHeartDisease(center=i, train=True, pooled=False, debug=debug),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=True  # Drop last batch if it's smaller than batch_size
        )
        for i in range(NUM_CLIENTS)
    ]
    
    test_dataloaders = [
        torch.utils.data.DataLoader(
            FedHeartDisease(center=i, train=False, pooled=False, debug=debug),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        for i in range(NUM_CLIENTS)
    ]
    
    # Benchmark 1: FedBN Baseline
    print("\n" + "-" * 80)
    print("BENCHMARK 1: FedBN Baseline")
    print("-" * 80)
    
    model_fedbn = FedBNHeartDiseaseBaseline(
        input_dim=13,
        output_dim=1,
        hidden_dim=64,
        use_batch_norm=True
    )
    
    fedbn_strategy = HybridFedAvg(
        training_dataloaders=train_dataloaders,
        model=model_fedbn,
        loss=BaselineLoss(),
        optimizer_class=torch.optim.SGD,
        learning_rate=0.01,
        num_updates=50,
        nrounds=5,  # Quick benchmark
        use_divergence_weighting=False,  # Standard FedAvg with BN
        device="cpu"
    )
    
    fedbn_model, fedbn_metrics = fedbn_strategy.run()
    print(f"\nFedBN - Final Loss: {fedbn_metrics['round_losses'][-1]:.4f}")
    
    # Benchmark 2: Hybrid Personalization with Divergence Weighting
    print("\n" + "-" * 80)
    print("BENCHMARK 2: Hybrid Personalization (FedBN + Divergence Weighting)")
    print("-" * 80)
    
    model_hybrid = FedBNHeartDiseaseBaseline(
        input_dim=13,
        output_dim=1,
        hidden_dim=64,
        use_batch_norm=True
    )
    
    hybrid_strategy = HybridFedAvg(
        training_dataloaders=train_dataloaders,
        model=model_hybrid,
        loss=BaselineLoss(),
        optimizer_class=torch.optim.SGD,
        learning_rate=0.01,
        num_updates=50,
        nrounds=5,
        use_divergence_weighting=True,  # Enable divergence-based weighting
        divergence_metric="l2",
        device="cpu"
    )
    
    hybrid_model, hybrid_metrics = hybrid_strategy.run()
    print(f"\nHybrid - Final Loss: {hybrid_metrics['round_losses'][-1]:.4f}")
    
    # Evaluation on test sets
    print("\n" + "-" * 80)
    print("EVALUATION ON TEST SETS")
    print("-" * 80)
    
    # Set models to eval mode for testing
    fedbn_model.eval()
    hybrid_model.eval()
    
    # FedBN evaluation
    print("\nFedBN Results:")
    fedbn_results = evaluate_model_on_tests(fedbn_model, test_dataloaders, metric)
    for client_id, auc in fedbn_results.items():
        print(f"  Client {client_id}: AUC = {auc:.4f}")
    
    fedbn_summary = summarize_results(fedbn_results, fedbn_metrics['round_losses'])
    
    # Hybrid evaluation
    print("\nHybrid Results:")
    hybrid_results = evaluate_model_on_tests(hybrid_model, test_dataloaders, metric)
    for client_id, auc in hybrid_results.items():
        print(f"  Client {client_id}: AUC = {auc:.4f}")
    
    hybrid_summary = summarize_results(hybrid_results, hybrid_metrics['round_losses'])
    
    # Print summaries
    print("\n" + "=" * 80)
    print("SUMMARY RESULTS")
    print("=" * 80)
    
    print("\nFedBN Personalization:")
    print(f"  Mean Performance: {fedbn_summary['mean_performance']:.4f}")
    print(f"  Std Performance: {fedbn_summary['std_performance']:.4f}")
    print(f"  Fairness (Min/Max Ratio): {fedbn_summary['fairness_min_max_ratio']:.4f}")
    print(f"  Convergence Stability: {fedbn_summary['convergence_stability']:.4f}")
    
    print("\nHybrid Personalization:")
    print(f"  Mean Performance: {hybrid_summary['mean_performance']:.4f}")
    print(f"  Std Performance: {hybrid_summary['std_performance']:.4f}")
    print(f"  Fairness (Min/Max Ratio): {hybrid_summary['fairness_min_max_ratio']:.4f}")
    print(f"  Convergence Stability: {hybrid_summary['convergence_stability']:.4f}")
    
    improvement = (
        (hybrid_summary['mean_performance'] - fedbn_summary['mean_performance']) /
        fedbn_summary['mean_performance'] * 100
    )
    print(f"\nImprovement (Hybrid vs FedBN): {improvement:+.2f}%")
    
    return {
        'fedbn': fedbn_summary,
        'hybrid': hybrid_summary,
        'improvement': improvement
    }


def main():
    """Main benchmark runner."""
    parser = argparse.ArgumentParser(description="Personalization Methods Benchmark")
    parser.add_argument(
        "--dataset",
        type=str,
        default="heart_disease",
        choices=["heart_disease", "tcga", "ixi"],
        help="Dataset to benchmark"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Use debug mode (smaller dataset)"
    )
    
    args = parser.parse_args()
    
    if args.dataset == "heart_disease":
        results = run_heart_disease_benchmark(debug=args.debug)
    else:
        print(f"Dataset {args.dataset} not yet implemented in this benchmark")
        print("Supported: heart_disease")
        return
    
    print("\n" + "=" * 80)
    print("BENCHMARK COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
