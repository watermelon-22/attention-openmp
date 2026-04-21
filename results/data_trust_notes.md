# Data Trust Notes

This file labels the current result sets by trust level after the authoritative raw rerun was regenerated and synced into the repository.

## Trusted Main Operating Point

Use these as the default evidence for README/report drafting:

- `results/raw-results/main_working_point_omp_naive.csv`
- `results/raw-results/main_working_point_c2.csv`
- `results/raw-results/main_working_point_c3.csv`
- `results/raw-results/tile_sensitivity_tile16.csv`
- `results/raw-results/tile_sensitivity_tile32.csv`
- `results/raw-results/tile_sensitivity_tile64.csv`
- the matching derived rows in:
  - `results/main_working_point_summary.csv`
  - `results/main_working_point_batches.csv`
  - `results/tile_sensitivity_main_point.csv`

Why this category:

- the repository now contains authoritative raw rerun CSV files under `results/raw-results/`
- all rows target the same main operating point:
  - `N=1024`
  - `D=DK=DV=128`
  - `threads=4` for OpenMP and BLAS paths
  - `tile_size=32` for optimized handwritten paths
  - `runs=20`
  - `warmup=2`
  - `OMP_PROC_BIND=close`
  - `OMP_PLACES=cores`
- `omp_naive` and `C2` are stable by `median_total_time`, `min_total_time`, and `max_total_time`
- `C3` remains trusted for `median_total_time`; it has one visible outlier, but `median` and `min` stay tightly grouped
- tile-size selection now comes from authoritative raw CSV rather than historical packaging

## Usable But Noisy

Use these with caution and clear caveats:

- `results/raw-results/main_working_point_serial.csv`
- `results/raw-results/main_working_point_c1.csv`
- `results/raw-results/main_working_point_blas.csv`
- the matching derived rows in `results/main_working_point_summary.csv` and `results/main_working_point_comparison.md`
- `results/exploratory_omp_naive_scaling.csv` at `N=256`, `N=512`, and `N=1024`

Why this category:

- shared-machine variation remained visible in the authoritative rerun for `serial`, `C1`, and `BLAS`
- those rows show large `max_total_time` / `stddev_total_time` relative to their medians
- these numbers are still useful for directional discussion, but not as the strongest headline evidence

## Exploratory Only

Treat these as hypothesis-generating, not conclusion-supporting:

- `results/exploratory_omp_naive_scaling.csv` at `N=128`
- anomaly-heavy early sweeps outside the locked raw layer

Why this category:

- small problem sizes were dominated by runtime noise and parallel overhead effects
- some early sweeps showed obviously unstable speedups and were not rerun into the authoritative raw set

## Human Review Needed

Before final submission:

1. decide whether `serial`, `C1`, and `BLAS` remain in the headline comparison table or move to a clearly caveated appendix
2. decide whether broader exploratory `omp_naive` scaling should be rerun, or remain supporting-only
