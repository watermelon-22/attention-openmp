# Raw vs Derived Evidence Note

This file records the current evidence status of the repository.

## Current Status

The local repository now contains both:

- the authoritative raw `crunchy3` rerun CSV files under `results/raw-results/`
- the derived / packaged summaries used for README, report drafting, and local plotting

## Current Authoritative Raw Files

The current authoritative raw filenames are:

- `main_working_point_serial.csv`
- `main_working_point_omp_naive.csv`
- `main_working_point_c1.csv`
- `main_working_point_c2.csv`
- `main_working_point_c3.csv`
- `main_working_point_blas.csv`
- `tile_sensitivity_tile16.csv`
- `tile_sensitivity_tile32.csv`
- `tile_sensitivity_tile64.csv`

## Current Derived / Packaged Files

These local files are derived artifacts intended for reporting and plotting:

- `results/main_working_point_summary.csv`
- `results/main_working_point_batches.csv`
- `results/exploratory_omp_naive_scaling.csv`
- `results/main_working_point_comparison.md`
- `results/ablation_summary.md`
- `results/blas_comparison.md`
- `results/current_findings.md`
- `results/data_trust_notes.md`
- `results/figures/*.svg`

## What Has Been Verified Locally

The following local consistency checks were completed:

1. `results/main_working_point_summary.csv` was corrected to match the authoritative raw files in `results/raw-results/`
2. `results/main_working_point_batches.csv` now references the authoritative raw files directly
3. markdown tables were corrected to match the updated summary CSV and raw files
4. plotting outputs were regenerated from the corrected packaged summary CSV
5. `results/tile_sensitivity_main_point.csv` and `.md` were corrected to match the authoritative raw tile reruns

## What Remains Caveated

The following evidence caveats still remain:

- exploratory smaller-`N` campaigns were not rerun into `results/raw-results/`
- `serial`, `C1`, and `BLAS` are present in the authoritative raw layer, but their own rows still show notable outlier noise

## Next Human Step

1. decide whether `serial`, `C1`, and `BLAS` remain in the headline table or move to a caveated appendix
2. decide whether any broader exploratory campaigns should be rerun, or remain supporting-only
