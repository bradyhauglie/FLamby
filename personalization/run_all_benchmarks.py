"""
Master Benchmark Runner for All Personalization Methods

Runs comprehensive benchmarks across all available datasets and models.
"""

import sys
import os
import argparse
import json
from datetime import datetime
from typing import Dict, Any

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def run_benchmark(dataset: str, debug: bool = False) -> Dict[str, Any]:
    """
    Run benchmark for a specific dataset.
    
    Parameters:
    -----------
    dataset : str
        Dataset name ("heart_disease", "tcga", "ixi")
    debug : bool
        Whether to use debug mode (smaller dataset)
        
    Returns:
    --------
    Dict[str, Any]
        Benchmark results
    """
    print(f"\n{'='*80}")
    print(f"RUNNING BENCHMARK: {dataset.upper()}")
    print(f"{'='*80}")
    
    try:
        if dataset == "heart_disease":
            from personalization.benchmark_example import run_heart_disease_benchmark
            return run_heart_disease_benchmark(debug=debug)
        else:
            print(f"❌ Dataset {dataset} not yet implemented")
            return None
    except Exception as e:
        print(f"❌ Error running {dataset} benchmark: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """Main benchmark runner."""
    parser = argparse.ArgumentParser(
        description="Run all personalization benchmarks"
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="heart_disease",
        help="Comma-separated list of datasets to benchmark (default: heart_disease)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Use debug mode (smaller datasets)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/tmp/benchmark_results.json",
        help="Output file for results JSON"
    )
    
    args = parser.parse_args()
    
    # Parse datasets
    datasets = [d.strip() for d in args.datasets.split(",")]
    
    print("\n" + "="*80)
    print("PERSONALIZATION FRAMEWORK - COMPREHENSIVE BENCHMARK")
    print("="*80)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Datasets: {', '.join(datasets)}")
    print(f"Debug Mode: {args.debug}")
    print("="*80)
    
    results = {}
    
    for dataset in datasets:
        result = run_benchmark(dataset, debug=args.debug)
        if result:
            results[dataset] = result
    
    # Print summary
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)
    
    for dataset, result in results.items():
        if result:
            print(f"\n{dataset.upper()}:")
            if isinstance(result, dict):
                for method, metrics in result.items():
                    if isinstance(metrics, dict):
                        print(f"  {method}:")
                        for key, value in metrics.items():
                            if isinstance(value, float):
                                print(f"    {key}: {value:.4f}")
                            else:
                                print(f"    {key}: {value}")
    
    # Save results
    try:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n✓ Results saved to {args.output}")
    except Exception as e:
        print(f"\n❌ Error saving results: {e}")
    
    print("\n" + "="*80)
    print("BENCHMARK COMPLETED")
    print("="*80)


if __name__ == "__main__":
    main()
