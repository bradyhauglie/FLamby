"""
Generate plots from ablation and sensitivity analysis results.

This script reads JSON results from ablation and sensitivity analyses
and generates publication-quality plots showing:
- Ablation study impacts (batch norm, divergence weighting, divergence metrics)
- Sensitivity analysis curves (learning rate, FL rounds, local updates, batch size)

Usage:
    python generate_plots.py --ablation /tmp/ablation_results.json
    python generate_plots.py --sensitivity /tmp/sensitivity_results.json
    python generate_plots.py --ablation /tmp/ablation_results.json --sensitivity /tmp/sensitivity_results.json
"""

import json
import argparse
import logging
from pathlib import Path
from typing import Dict, Any
import numpy as np

# Import plotting libraries
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    print("Warning: matplotlib and/or seaborn not available. Install with:")
    print("  pip install matplotlib seaborn")

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Set plotting style
if PLOTTING_AVAILABLE:
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 6)
    plt.rcParams['font.size'] = 11
    plt.rcParams['lines.linewidth'] = 2


def load_json(filepath: str) -> Dict[str, Any]:
    """Load JSON results file."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}")
        return None
    except json.JSONDecodeError:
        logger.error(f"Invalid JSON: {filepath}")
        return None


def plot_ablation(ablation_data: Dict[str, Any], output_dir: Path):
    """Generate ablation study plots."""
    if not PLOTTING_AVAILABLE:
        logger.warning("Plotting not available; skipping ablation plots")
        return
    
    logger.info("\n📊 Generating ablation plots...")
    
    # Extract results for first dataset (assumes single dataset)
    datasets = ablation_data.get("datasets", {})
    if not datasets:
        logger.error("No datasets in ablation results")
        return
    
    dataset_name = list(datasets.keys())[0]
    ablations = datasets[dataset_name].get("ablations", {})
    
    if not ablations:
        logger.error("No ablations in results")
        return
    
    # Extract metrics
    names = []
    metrics = []
    std_devs = []
    
    for ablation_name, ablation_result in ablations.items():
        if ablation_result.get("status") == "✓ Success":
            names.append(ablation_name.replace("_", " ").title())
            metrics.append(ablation_result.get("final_metric", 0))
            std_devs.append(ablation_result.get("per_client_std", 0))
    
    if not names:
        logger.error("No successful ablations found")
        return
    
    # Plot 1: Final Metrics Comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.Set3(np.linspace(0, 1, len(names)))
    bars = ax.bar(range(len(names)), metrics, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for i, (bar, metric) in enumerate(zip(bars, metrics)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{metric:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Component Configuration', fontsize=12, fontweight='bold')
    ax.set_ylabel('Final Metric (Accuracy)', fontsize=12, fontweight='bold')
    ax.set_title(f'Ablation Study: Component Impact on {dataset_name.upper()}', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, max(metrics) * 1.15)
    
    plt.tight_layout()
    plot_path = output_dir / "ablation_metrics.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"  ✓ Saved: {plot_path}")
    plt.close()
    
    # Plot 2: Fairness Comparison (Per-client Std)
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(names)), std_devs, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Add value labels
    for i, (bar, std) in enumerate(zip(bars, std_devs)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{std:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Component Configuration', fontsize=12, fontweight='bold')
    ax.set_ylabel('Per-Client Std Dev', fontsize=12, fontweight='bold')
    ax.set_title(f'Ablation Study: Fairness (Per-Client Variance) on {dataset_name.upper()}', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, max(std_devs) * 1.15)
    
    plt.tight_layout()
    plot_path = output_dir / "ablation_fairness.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"  ✓ Saved: {plot_path}")
    plt.close()
    
    # Plot 3: Metrics vs Fairness Trade-off
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(std_devs, metrics, s=300, c=range(len(names)), 
                        cmap='viridis', alpha=0.6, edgecolor='black', linewidth=2)
    
    # Add labels for each point
    for i, name in enumerate(names):
        ax.annotate(name, (std_devs[i], metrics[i]), 
                   xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    ax.set_xlabel('Per-Client Std Dev (Fairness)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Final Metric (Accuracy)', fontsize=12, fontweight='bold')
    ax.set_title(f'Ablation Study: Accuracy vs Fairness Trade-off on {dataset_name.upper()}', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = output_dir / "ablation_tradeoff.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"  ✓ Saved: {plot_path}")
    plt.close()


def plot_sensitivity(sensitivity_data: Dict[str, Any], output_dir: Path):
    """Generate sensitivity analysis plots."""
    if not PLOTTING_AVAILABLE:
        logger.warning("Plotting not available; skipping sensitivity plots")
        return
    
    logger.info("\n📊 Generating sensitivity plots...")
    
    dataset_name = sensitivity_data.get("dataset", "unknown")
    sensitivity = sensitivity_data.get("sensitivity", {})
    
    if not sensitivity:
        logger.error("No sensitivity data in results")
        return
    
    # Plot 1: Learning Rate Sensitivity
    if "learning_rate" in sensitivity:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        lr_data = sensitivity["learning_rate"]
        lrs = []
        metrics = []
        stds = []
        
        for lr_key in sorted(lr_data.keys(), key=lambda x: float(x.split('_')[1])):
            if lr_data[lr_key].get("status") == "✓ Success":
                lrs.append(float(lr_key.split('_')[1]))
                metrics.append(lr_data[lr_key].get("final_metric", 0))
                stds.append(lr_data[lr_key].get("per_client_std", 0))
        
        # Metrics vs LR
        ax1.plot(lrs, metrics, marker='o', linewidth=2.5, markersize=8, color='#1f77b4')
        ax1.fill_between(lrs, np.array(metrics) - np.array(stds), np.array(metrics) + np.array(stds), 
                        alpha=0.2, color='#1f77b4', label='±Std Dev')
        ax1.set_xlabel('Learning Rate', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Final Metric (Accuracy)', fontsize=11, fontweight='bold')
        ax1.set_title(f'Learning Rate Sensitivity on {dataset_name.upper()}', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        ax1.set_xscale('log')
        
        # Fairness vs LR
        ax2.plot(lrs, stds, marker='s', linewidth=2.5, markersize=8, color='#ff7f0e')
        ax2.set_xlabel('Learning Rate', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Per-Client Std Dev', fontsize=11, fontweight='bold')
        ax2.set_title(f'Learning Rate Impact on Fairness', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_xscale('log')
        
        plt.tight_layout()
        plot_path = output_dir / "sensitivity_learning_rate.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"  ✓ Saved: {plot_path}")
        plt.close()
    
    # Plot 2: Number of Rounds Sensitivity
    if "num_rounds" in sensitivity:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        rounds_data = sensitivity["num_rounds"]
        rounds_list = []
        metrics = []
        stds = []
        
        for rounds_key in sorted(rounds_data.keys(), key=lambda x: int(x.split('_')[1])):
            if rounds_data[rounds_key].get("status") == "✓ Success":
                rounds_list.append(int(rounds_key.split('_')[1]))
                metrics.append(rounds_data[rounds_key].get("final_metric", 0))
                stds.append(rounds_data[rounds_key].get("per_client_std", 0))
        
        # Metrics vs Rounds
        ax1.plot(rounds_list, metrics, marker='o', linewidth=2.5, markersize=8, color='#2ca02c')
        ax1.fill_between(rounds_list, np.array(metrics) - np.array(stds), np.array(metrics) + np.array(stds),
                        alpha=0.2, color='#2ca02c', label='±Std Dev')
        ax1.set_xlabel('Number of FL Rounds', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Final Metric (Accuracy)', fontsize=11, fontweight='bold')
        ax1.set_title(f'FL Rounds Sensitivity on {dataset_name.upper()}', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Fairness vs Rounds
        ax2.plot(rounds_list, stds, marker='s', linewidth=2.5, markersize=8, color='#d62728')
        ax2.set_xlabel('Number of FL Rounds', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Per-Client Std Dev', fontsize=11, fontweight='bold')
        ax2.set_title(f'FL Rounds Impact on Fairness', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = output_dir / "sensitivity_rounds.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"  ✓ Saved: {plot_path}")
        plt.close()
    
    # Plot 3: Local Updates Sensitivity
    if "num_updates" in sensitivity:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        updates_data = sensitivity["num_updates"]
        updates_list = []
        metrics = []
        stds = []
        
        for updates_key in sorted(updates_data.keys(), key=lambda x: int(x.split('_')[1])):
            if updates_data[updates_key].get("status") == "✓ Success":
                updates_list.append(int(updates_key.split('_')[1]))
                metrics.append(updates_data[updates_key].get("final_metric", 0))
                stds.append(updates_data[updates_key].get("per_client_std", 0))
        
        # Metrics vs Updates
        ax1.plot(updates_list, metrics, marker='o', linewidth=2.5, markersize=8, color='#9467bd')
        ax1.fill_between(updates_list, np.array(metrics) - np.array(stds), np.array(metrics) + np.array(stds),
                        alpha=0.2, color='#9467bd', label='±Std Dev')
        ax1.set_xlabel('Local Update Steps', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Final Metric (Accuracy)', fontsize=11, fontweight='bold')
        ax1.set_title(f'Local Updates Sensitivity on {dataset_name.upper()}', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Fairness vs Updates
        ax2.plot(updates_list, stds, marker='s', linewidth=2.5, markersize=8, color='#8c564b')
        ax2.set_xlabel('Local Update Steps', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Per-Client Std Dev', fontsize=11, fontweight='bold')
        ax2.set_title(f'Local Updates Impact on Fairness', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = output_dir / "sensitivity_updates.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"  ✓ Saved: {plot_path}")
        plt.close()
    
    # Plot 4: Batch Size Sensitivity
    if "batch_size" in sensitivity:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        bs_data = sensitivity["batch_size"]
        batch_sizes = []
        metrics = []
        stds = []
        
        for bs_key in sorted(bs_data.keys(), key=lambda x: int(x.split('_')[1])):
            if bs_data[bs_key].get("status") == "✓ Success":
                batch_sizes.append(int(bs_key.split('_')[1]))
                metrics.append(bs_data[bs_key].get("final_metric", 0))
                stds.append(bs_data[bs_key].get("per_client_std", 0))
        
        # Metrics vs Batch Size
        ax1.plot(batch_sizes, metrics, marker='o', linewidth=2.5, markersize=8, color='#e377c2')
        ax1.fill_between(batch_sizes, np.array(metrics) - np.array(stds), np.array(metrics) + np.array(stds),
                        alpha=0.2, color='#e377c2', label='±Std Dev')
        ax1.set_xlabel('Batch Size', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Final Metric (Accuracy)', fontsize=11, fontweight='bold')
        ax1.set_title(f'Batch Size Sensitivity on {dataset_name.upper()}', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Fairness vs Batch Size
        ax2.plot(batch_sizes, stds, marker='s', linewidth=2.5, markersize=8, color='#7f7f7f')
        ax2.set_xlabel('Batch Size', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Per-Client Std Dev', fontsize=11, fontweight='bold')
        ax2.set_title(f'Batch Size Impact on Fairness', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = output_dir / "sensitivity_batch_size.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"  ✓ Saved: {plot_path}")
        plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Generate plots from ablation and sensitivity analysis results"
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default=None,
        help="Path to ablation results JSON file"
    )
    parser.add_argument(
        "--sensitivity",
        type=str,
        default=None,
        help="Path to sensitivity results JSON file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for plots (default: script directory)"
    )
    
    args = parser.parse_args()
    
    # Determine output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = Path(__file__).parent
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"\n{'='*80}")
    logger.info(f"PERSONALIZATION ANALYSIS - PLOT GENERATION")
    logger.info(f"{'='*80}\n")
    logger.info(f"Output directory: {output_dir}\n")
    
    # Generate ablation plots
    if args.ablation:
        logger.info(f"Loading ablation results: {args.ablation}")
        ablation_data = load_json(args.ablation)
        if ablation_data:
            plot_ablation(ablation_data, output_dir)
    
    # Generate sensitivity plots
    if args.sensitivity:
        logger.info(f"Loading sensitivity results: {args.sensitivity}")
        sensitivity_data = load_json(args.sensitivity)
        if sensitivity_data:
            plot_sensitivity(sensitivity_data, output_dir)
    
    logger.info(f"\n{'='*80}")
    logger.info("PLOT GENERATION COMPLETE")
    logger.info(f"{'='*80}\n")
    logger.info(f"All plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
