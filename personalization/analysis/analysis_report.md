# Personalization Methods - Comparative Analysis

*Source: /tmp/full_benchmark_results.json*

## Dataset: heart_disease

| Strategy | AUC | Dice | Accuracy | Per-client mean | Per-client std |
|---|---:|---:|---:|---:|---:|
| fedbn | 0.8134 | 0.6100 | 0.6929 | 0.5634 | 0.1357 |
| hybrid_personalization | 0.8201 | 0.5079 | 0.6339 | 0.5274 | 0.1781 |

### Ranking by AUC
1. **hybrid_personalization** — AUC: 0.8201 | per-client std: 0.17809506586891155
2. **fedbn** — AUC: 0.8134 | per-client std: 0.13570397293347553

## Dataset: tcga_brca

| Strategy | AUC | Dice | Accuracy | Per-client mean | Per-client std |
|---|---:|---:|---:|---:|---:|
| fedbn | N/A | N/A | 0.7172 | 0.7019 | 0.2144 |
| hybrid_personalization | N/A | N/A | 0.3832 | 0.3840 | 0.2281 |
