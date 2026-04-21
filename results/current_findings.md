# Current Findings Package

This directory contains the final derived summaries for the submission-ready repository state.

## Final Authoritative Tables

Use these as the primary result tables:

- `results/main_working_point_comparison.md`
- `results/ablation_summary.md`
- `results/blas_comparison.md`
- `results/tile_sensitivity_main_point.md`

Their numeric source of truth is the locked raw rerun layer in:

- `results/raw-results/`

## Final Figures

Use these as the primary result figures:

- `results/figures/ablation_total.svg`
- `results/figures/stage_breakdown.svg`
- `results/figures/blas_vs_handwritten.svg`

These figures were regenerated from the corrected packaged summaries after the authoritative raw rerun was synced locally.

## Final Main Working-Point Story

Operating point:

- `N=1024`
- `D=DK=DV=128`
- `threads=4`
- `tile_size=32`
- `runs=20`
- `warmup=2`
- `OMP_PROC_BIND=close`
- `OMP_PLACES=cores`

Headline comparison focus:

- `omp_naive`
- `C1`
- `C2`
- `C3`
- `BLAS baseline`

`serial` remains available as a reference baseline, but it is treated as caveated/appendix material rather than a headline final-comparison row.

## Final Supported Takeaways

1. `C2` slightly improves on `omp_naive` at the locked main operating point.
2. `C3` is the strongest handwritten end-to-end result in the locked raw rerun.
3. BLAS is a meaningful external baseline for `score` and `output`, but it does not replace the rest of the pipeline.
4. `tile_size=32` is the selected default because it is the fastest choice in the locked tile-sensitivity rerun.

## Evidence Boundary

- locked raw layer:
  - `results/raw-results/*.csv`
- derived tables:
  - `results/*.md`
  - `results/main_working_point_summary.csv`
  - `results/main_working_point_batches.csv`
  - `results/tile_sensitivity_main_point.csv`
- generated figures:
  - `results/figures/*.svg`

For the exact raw-vs-derived verification note, see:

- `results/raw_vs_derived_note.md`
- `results/data_trust_notes.md`
