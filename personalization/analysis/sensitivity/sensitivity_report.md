# Sensitivity Analysis Report

*Dataset: heart_disease*

*Generated: 2025-11-28T18:14:34.316131*


## Learning Rate Sensitivity

| Learning Rate | Final Loss | Final Metric | Per-client Std |
|---|---:|---:|---:|
| 0.001 | 0.6283 | 0.6654 | 0.1305 |
| 0.005 | 0.6570 | 0.6142 | 0.1801 |
| 0.01 | 0.6937 | 0.4921 | 0.1077 |
| 0.05 | 0.6241 | 0.7638 | 0.0599 |

### Interpretation
- **Best learning rate**: 0.05 (metric: 0.7638)


## Number of FL Rounds Sensitivity

| FL Rounds | Final Loss | Final Metric | Per-client Std |
|---|---:|---:|---:|
| 3 | 0.6529 | 0.5551 | 0.1872 |
| 5 | 0.6919 | 0.4882 | 0.2040 |
| 10 | 0.6832 | 0.5000 | 0.1908 |

### Interpretation
- Shows how convergence improves with more FL rounds


## Local Update Steps Sensitivity

| Update Steps | Final Loss | Final Metric | Per-client Std |
|---|---:|---:|---:|
| 1 | 0.7148 | 0.4409 | 0.0557 |
| 3 | 0.6587 | 0.6890 | 0.0464 |
| 5 | 0.6657 | 0.6535 | 0.0651 |
| 10 | 0.6617 | 0.6457 | 0.0438 |

### Interpretation
- Shows trade-off between local computation and global synchronization


## Batch Size Sensitivity

| Batch Size | Final Loss | Final Metric | Per-client Std |
|---|---:|---:|---:|
| 8 | 0.7081 | 0.4961 | 0.0643 |
| 16 | 0.7158 | 0.5000 | 0.2237 |
| 32 | 0.7368 | 0.4252 | 0.2052 |

### Interpretation
- Shows effect of minibatch size on convergence and fairness
