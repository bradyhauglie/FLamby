# Ablation Study Report

*Generated: 2025-11-28T18:11:39.775547*

## Dataset: HEART_DISEASE

| Component | Final Loss | Final Metric | Per-client Std | Status |
|-----------|-----------|----------|------|--------|
| fedbn_no_bn | 0.6237 | 0.6890 | 0.1176 | ✓ Success |
| fedbn_with_bn | 0.7324 | 0.3071 | 0.0775 | ✓ Success |
| hybrid_no_weighting | 0.7078 | 0.5354 | 0.1863 | ✓ Success |
| hybrid_with_weighting | 0.6975 | 0.4882 | 0.0805 | ✓ Success |
| hybrid_divergence_l2 | 0.6992 | 0.5276 | 0.0567 | ✓ Success |
| hybrid_divergence_cosine | 0.7154 | 0.4843 | 0.2147 | ✓ Success |

### Key Findings

- **Best performer**: fedbn_no_bn (metric: 0.6890)
- **Batch Norm effect**: -0.3819 (with BN: 0.3071, without: 0.6890)
- **Divergence weighting effect**: -0.0472 (with weighting: 0.4882, without: 0.5354)
