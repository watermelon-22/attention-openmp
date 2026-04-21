# Main Working-Point Validation Note

## Exact Main Operating Point

The current main operating point used for the strongest comparisons is:

- `N=1024`
- `D=DK=DV=128`
- `threads=4` for OpenMP and BLAS paths
- `tile_size=32` for optimized handwritten paths
- `runs=20`
- `warmup=2`
- pinned execution policy:
  - `OMP_PROC_BIND=close`
  - `OMP_PLACES=cores`

## Why This Operating Point Is Treated As Trusted

- it now has an authoritative raw rerun layer under `results/raw-results/`
- `omp_naive`, `C2`, and `C3` all use the same exact operating point and are compared via `median_total_time`
- the BLAS comparison and tile-sensitivity checks were also rerun at this same operating point
- the metric used for the main conclusion is `median_total_time`, which is more robust than raw average total time on shared infrastructure

## Variant-Level Caveat

At this operating point, not every version is equally clean:

- `omp_naive` and `C2` are the most stable main comparison rows
- `C3` remains trusted by `median_total_time`, but it still shows one visible outlier in `max_total_time`
- `serial`, `C1`, and `BLAS` show stronger outlier noise and should be treated with more caution

## Why Smaller-N Results Are Not Headline Evidence

Smaller and broader sweep results are not ignored, but they should not drive the main conclusions.

In particular:

- `N=128` exploratory scaling is too noise-sensitive and remains exploratory only
- `N=256` and `N=512` scaling are directionally useful, but still noisier than the main operating point
- shared-node drift affected `serial` especially strongly, and also remained visible for `C1` and `BLAS`

## Recommended Use

- use this operating point for the headline ablation figure and main results table
- use smaller-`N` results only as supporting or exploratory context
