# Results Guide

This directory keeps the evidence behind the repository's performance claims.

## Main Files

- `main_working_point_comparison.md`: headline comparison across the final staged implementations
- `ablation_summary.md`: optimization-stage-by-stage discussion
- `blas_comparison.md`: BLAS-backed comparison for the dominant matrix kernels
- `tile_sensitivity_main_point.md`: tile-size comparison at the locked operating point
- `current_findings.md`: concise statement of the strongest current conclusions
- `main_working_point_validation.md`: validation notes for the final comparison set
- `data_trust_notes.md`: notes about trusted vs noisier measurements

## Data Layout

- `figures/`: SVG figures used for the public presentation of results
- `raw-results/`: raw CSV and `perf` outputs kept for reproducibility
- top-level CSV files: cleaned summaries used by the markdown analyses and plots

The repository keeps both summary artifacts and raw evidence so that the performance story remains inspectable rather than purely narrative.
