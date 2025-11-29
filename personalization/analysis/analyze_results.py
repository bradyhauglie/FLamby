"""
Analyze benchmark result JSON files and compare personalization methods.

Outputs:
 - /tmp/personalization_analysis.json : machine-readable summary
 - personalization/analysis/analysis_report.md : human-readable report

The script searches for result files in /tmp and in the repository. It is robust
against missing per-client metrics and will report what is available.
"""
import json
import os
from pathlib import Path
from statistics import mean, stdev, pstdev

RESULT_PATHS = [
    '/tmp/full_benchmark_results.json',
    '/tmp/benchmark_results.json',
    '/tmp/results.json',
    'results.json',
]

OUT_JSON = '/tmp/personalization_analysis.json'
OUT_MD = Path(__file__).resolve().parent / 'analysis_report.md'


def find_result_file():
    # Check common paths first
    for p in RESULT_PATHS:
        if os.path.exists(p):
            return p
    # Otherwise search repo for *.json that look like benchmarks
    for root, dirs, files in os.walk(Path(__file__).resolve().parents[2]):
        for f in files:
            if f.endswith('.json'):
                fp = os.path.join(root, f)
                # Heuristic: contains 'benchmark' or 'results' or 'full_benchmark'
                low = f.lower()
                if 'benchmark' in low or 'result' in low:
                    return fp
    return None


def safe_get(d, keys, default=None):
    x = d
    for k in keys:
        if isinstance(x, dict) and k in x:
            x = x[k]
        else:
            return default
    return x


def extract_per_client_metrics(strategy_data):
    # Try several possible keys where per-client metrics may be stored
    candidates = ['per_client_metrics', 'per_client', 'client_metrics', 'per_client_auc', 'per_client_accuracy']
    for c in candidates:
        v = strategy_data.get(c)
        if v:
            return v
    # Try to detect in 'metrics' as dict of lists
    metrics = strategy_data.get('metrics') or {}
    if isinstance(metrics, dict):
        # Look for 'per_client' inside metrics
        for k,v in metrics.items():
            if isinstance(v, list) and len(v) > 1:
                return {f'client_{i}': val for i,val in enumerate(v)}
    return None


def get_metric_value(metrics_dict, metric_names):
    # metrics_dict likely contains keys like 'auc', 'dice', 'accuracy'
    if not metrics_dict:
        return None
    for name in metric_names:
        if name in metrics_dict:
            return metrics_dict[name]
    # try case-insensitive
    keys = {k.lower(): k for k in metrics_dict.keys()}
    for name in metric_names:
        if name.lower() in keys:
            return metrics_dict[keys[name.lower()]]
    return None


def analyze(results):
    summary = {}
    # results may have top-level 'results' per dataset or be per-dataset itself
    datasets = {}
    if 'results' in results and isinstance(results['results'], dict):
        datasets = results['results']
    else:
        # maybe results is a dataset keyed dict
        datasets = results

    for ds_name, ds_data in datasets.items():
        summary[ds_name] = {}
        strategies = safe_get(ds_data, ['strategies'], default=ds_data.get('strategies') or {})
        if not strategies:
            # maybe ds_data itself is a strategy map
            strategies = ds_data if isinstance(ds_data, dict) else {}
        ds_summary = {}
        for strat_name, strat_data in strategies.items():
            ssum = {}
            # Try to get final metrics
            metrics = strat_data.get('metrics') or {}
            # If metrics is a scalar (e.g., accuracy), normalize to dict
            if isinstance(metrics, (float, int)):
                metrics = {'accuracy': metrics}
            # AUC
            auc = strat_data.get('auc') or get_metric_value(metrics, ['auc', 'AUC', 'auroc'])
            ssum['auc'] = auc
            # Dice
            dice = strat_data.get('dice') or get_metric_value(metrics, ['dice', 'dice_coef', 'dice_coefficient'])
            ssum['dice'] = dice
            # Accuracy (fallback for datasets that report accuracy)
            acc = get_metric_value(metrics, ['accuracy', 'acc', 'accuracy_score'])
            ssum['accuracy'] = acc
            # Per-client accuracies
            per_client = extract_per_client_metrics(strat_data)
            # If per_client is a dict or list, transform to list of floats
            client_vals = None
            if per_client is None and isinstance(metrics, dict):
                # try metrics['per_client_accuracy'] etc
                for k in metrics.keys():
                    if 'per' in k.lower() and ('client' in k.lower() or 'clients' in k.lower()):
                        pc = metrics[k]
                        if isinstance(pc, list):
                            client_vals = pc
            elif isinstance(per_client, dict):
                # values may be per metric; attempt to extract numeric values
                vals = []
                for v in per_client.values():
                    try:
                        vals.append(float(v))
                    except Exception:
                        continue
                client_vals = vals if vals else None
            elif isinstance(per_client, list):
                client_vals = []
                for v in per_client:
                    try:
                        client_vals.append(float(v))
                    except Exception:
                        pass
                if not client_vals:
                    client_vals = None
            ssum['per_client'] = client_vals
            if client_vals:
                try:
                    ssum['per_client_variance'] = pstdev(client_vals)**2 if len(client_vals)>0 else 0.0
                    ssum['per_client_std'] = pstdev(client_vals)
                    ssum['per_client_mean'] = mean(client_vals)
                except Exception:
                    ssum['per_client_variance'] = None
                    ssum['per_client_std'] = None
                    ssum['per_client_mean'] = None
            else:
                ssum['per_client_variance'] = None
                ssum['per_client_std'] = None
                ssum['per_client_mean'] = None

            ds_summary[strat_name] = ssum
        summary[ds_name] = ds_summary
    return summary


def render_md(summary, source_file):
    lines = []
    lines.append('# Personalization Methods - Comparative Analysis')
    lines.append('')
    lines.append(f'*Source: {source_file}*')
    lines.append('')
    for ds, ds_sum in summary.items():
        lines.append(f'## Dataset: {ds}')
        lines.append('')
        if not ds_sum:
            lines.append('No strategy results found for this dataset.')
            lines.append('')
            continue
        # table header
        lines.append('| Strategy | AUC | Dice | Accuracy | Per-client mean | Per-client std |')
        lines.append('|---|---:|---:|---:|---:|---:|')
        for strat, metrics in ds_sum.items():
            auc = metrics.get('auc')
            dice = metrics.get('dice')
            acc = metrics.get('accuracy')
            pcm = metrics.get('per_client_mean')
            pcs = metrics.get('per_client_std')
            def fmt(x):
                if x is None:
                    return 'N/A'
                try:
                    return f'{float(x):.4f}'
                except Exception:
                    return str(x)
            lines.append(f'| {strat} | {fmt(auc)} | {fmt(dice)} | {fmt(acc)} | {fmt(pcm)} | {fmt(pcs)} |')
        lines.append('')
        # ranking by AUC if available
        ranked = [(s, m) for s,m in ds_sum.items() if m.get('auc') is not None]
        if ranked:
            ranked.sort(key=lambda x: x[1]['auc'], reverse=True)
            lines.append('### Ranking by AUC')
            for i,(s,m) in enumerate(ranked, start=1):
                lines.append(f'{i}. **{s}** — AUC: {m["auc"]:.4f} | per-client std: {m.get("per_client_std") or "N/A"}')
            lines.append('')
    return '\n'.join(lines)


def main():
    src = find_result_file()
    if not src:
        print('No result JSON file found in /tmp or repo. Please provide a results JSON at /tmp/full_benchmark_results.json or run the benchmarks first.')
        return 2
    print('Using results file:', src)
    with open(src, 'r') as f:
        try:
            results = json.load(f)
        except Exception as e:
            print('Failed to parse JSON:', e)
            return 2
    summary = analyze(results)
    # Save JSON
    with open(OUT_JSON, 'w') as f:
        json.dump({'source': src, 'summary': summary}, f, indent=2)
    # Save MD
    md = render_md(summary, src)
    with open(OUT_MD, 'w') as f:
        f.write(md)
    print('Analysis written to:', OUT_JSON, 'and', OUT_MD)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
